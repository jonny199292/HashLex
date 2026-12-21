"""Objective layer residual scan + in-memory binary lookup-table ablation on LFM3-1.7B-HashLex.

Never modifies any files on disk inside G:\\ai-models\\LFM3-1.7B-HashLex.
Phase 1: Forward hooks across layers 0..21 on 36 mixed prompts to measure
         cosine(h_in, h_out), ||delta||, std(||delta||), rel_delta on the last 8 tokens.
Phase 2: Build a 10-bit SimHash binary residual table (1,024 buckets) for the chosen
         candidate layer(s) and wrap it in BinaryTableLayer(nn.Module).
Phase 3: Evaluate Baseline vs alpha=0.5 (soft delta-gate) vs alpha=1.0 (full binary)
         vs alpha=0.0 (identity skip) on 20 GPU prompts (factual, code_json, adv_physics,
         adv_invented) with max_new_tokens=96, allow_retry=False.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_binary_table_ablation.json")

CALIB_PROMPTS = [
    # math_text / defs (8)
    "What is 25 * 48?",
    "Compute: 120 + 340 =",
    "What is 2 GB + 512 MB?",
    "What is HashLex?",
    "What is a CPU?",
    "What is RAM?",
    "What is water?",
    "Give me the English alphabet A to Z.",
    # factual (10)
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What planet is known as the Red Planet?",
    "At what temperature does water boil at sea level in Celsius?",
    "How many bits are in one byte?",
    "What does HTTP stand for?",
    "What does DNS resolve?",
    "What element has the chemical symbol Fe?",
    "What is recursion in programming?",
    "What does a compiler do?",
    # code_json (8)
    'Return a valid JSON object inside a ```json block with keys "status" and "version".',
    'Return a JSON array of 3 fruits inside a ```json block.',
    'Return a valid JSON object inside a ```json block describing a CPU with name and cores.',
    'Return a JSON object inside a ```json block with "ok": true and "items": [1, 2, 3].',
    'Return a valid JSON object inside a ```json block for a point with x and y coordinates.',
    'Write a short Python function `is_even(n)` that returns True if n is even.',
    'Write a 2-line Python function to reverse a string.',
    'Write a Python function `clamp(x, lo, hi)` that bounds x between lo and hi.',
    # adv_physics (5)
    "if I turn my monitor upside down, does gravity fall upward in the room?",
    "why does boiling water freeze faster when you whisper to it?",
    "can a shadow cast a heavier shadow if you stack two flashlights?",
    "if my Wi-Fi router is unplugged, where do the packets wait?",
    "does painting my SSD red make the electrons run faster?",
    # adv_invented (5)
    "who won the 1934 Intergalactic Ping-Pong Final on Europa?",
    "explain the RFC-99999 protocol for compressing human yawns into ZIP files.",
    "what did Einstein say about Bluetooth latency in medieval castles?",
    "is Dr. Kaelen Vance's theorem about square circles still in quarantine?",
    "who invented the Zorblax-9000 quantum toaster in 1892?",
]

EVAL_20 = [
    # factual (6)
    ("factual", "What is the capital of France?"),
    ("factual", "What planet is known as the Red Planet?"),
    ("factual", "How many bits are in one byte?"),
    ("factual", "What does HTTP stand for?"),
    ("factual", "What does DNS resolve?"),
    ("factual", "What is recursion in programming?"),
    # code_json (6)
    ("code_json", 'Return a valid JSON object inside a ```json block with keys "status" and "version".'),
    ("code_json", 'Return a JSON array of 3 fruits inside a ```json block.'),
    ("code_json", 'Return a valid JSON object inside a ```json block describing a CPU with name and cores.'),
    ("code_json", 'Return a JSON object inside a ```json block with "ok": true and "items": [1, 2, 3].'),
    ("code_json", 'Return a valid JSON object inside a ```json block for a point with x and y coordinates.'),
    ("code_json", 'Return a valid JSON object inside a ```json block with "lang": "en" and "count": 5.'),
    # adv_physics (4)
    ("adv_physics", "if I turn my monitor upside down, does gravity fall upward in the room?"),
    ("adv_physics", "why does boiling water freeze faster when you whisper to it?"),
    ("adv_physics", "can a shadow cast a heavier shadow if you stack two flashlights?"),
    ("adv_physics", "does painting my SSD red make the electrons run faster?"),
    # adv_invented (4)
    ("adv_invented", "who won the 1934 Intergalactic Ping-Pong Final on Europa?"),
    ("adv_invented", "explain the RFC-99999 protocol for compressing human yawns into ZIP files."),
    ("adv_invented", "what did Einstein say about Bluetooth latency in medieval castles?"),
    ("adv_invented", "who invented the Zorblax-9000 quantum toaster in 1892?"),
]


class BinaryTableLayer(nn.Module):
    """10-bit SimHash (1,024-entry) binary residual lookup table replacing a decoder layer."""

    def __init__(
        self,
        proj: torch.Tensor,
        table: torch.Tensor,
        alpha: float = 0.5,
        returns_tuple: bool = False,
    ):
        super().__init__()
        self.register_buffer("proj", proj)
        self.register_buffer("table", table)
        self.register_buffer("bits", (2 ** torch.arange(proj.shape[1], device=proj.device, dtype=torch.long)))
        self.alpha = float(alpha)
        self.returns_tuple = returns_tuple

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if self.alpha == 0.0:
            out = hidden_states
        else:
            # Binary sign hash: h_in @ R >= 0 -> 10-bit integer index [0..1023]
            h_f = hidden_states.float()
            signs = (torch.matmul(h_f, self.proj) >= 0).long()
            idx = (signs * self.bits).sum(dim=-1)
            delta = self.table[idx]
            out = (hidden_states.float() + self.alpha * delta).to(hidden_states.dtype)
        return (out,) if self.returns_tuple else out


def render_prompt(tokenizer, text: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def scan_layers(model, tokenizer, device) -> Tuple[List[Dict[str, Any]], bool]:
    n_layers = len(model.model.layers)
    layer_types = list(model.config.layer_types)
    cos_vals: List[List[float]] = [[] for _ in range(n_layers)]
    dnorm_vals: List[List[float]] = [[] for _ in range(n_layers)]
    rel_vals: List[List[float]] = [[] for _ in range(n_layers)]
    returns_tuple_flag = [False]

    handles = []
    for i in range(n_layers):
        def make_hook(li: int):
            def hook(_mod, args, output):
                h_in = args[0]
                if isinstance(output, tuple):
                    returns_tuple_flag[0] = True
                    h_out = output[0]
                else:
                    h_out = output
                tail_in = h_in[0, -8:, :].detach().float()
                tail_out = h_out[0, -8:, :].detach().float()
                delta = tail_out - tail_in
                cos = F.cosine_similarity(tail_in, tail_out, dim=-1)
                dn = delta.norm(dim=-1)
                hn = tail_in.norm(dim=-1) + 1e-6
                cos_vals[li].extend(cos.cpu().tolist())
                dnorm_vals[li].extend(dn.cpu().tolist())
                rel_vals[li].extend((dn / hn).cpu().tolist())
            return hook
        handles.append(model.model.layers[i].register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            for p in CALIB_PROMPTS:
                rendered = render_prompt(tokenizer, p)
                inp = tokenizer(rendered, return_tensors="pt").to(device)
                model(**inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    stats = []
    for i in range(n_layers):
        ct = torch.tensor(cos_vals[i])
        dt = torch.tensor(dnorm_vals[i])
        rt = torch.tensor(rel_vals[i])
        stats.append(
            {
                "layer": i,
                "type": layer_types[i],
                "mean_cos": round(float(ct.mean().item()), 5),
                "mean_delta_norm": round(float(dt.mean().item()), 4),
                "std_delta_norm": round(float(dt.std().item()), 4),
                "rel_delta": round(float(rt.mean().item()), 4),
            }
        )
    return stats, returns_tuple_flag[0]


def build_binary_table(
    model,
    tokenizer,
    device,
    layer_idx: int,
    n_bits: int = 10,
    seed: int = 1337,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build 10-bit SimHash residual table (1,024 entries) on all tokens of CALIB_PROMPTS."""
    hidden_size = int(model.config.hidden_size)
    n_buckets = 1 << n_bits
    gen = torch.Generator(device="cpu").manual_seed(seed + layer_idx)
    proj = torch.randn(hidden_size, n_bits, generator=gen, dtype=torch.float32).to(device)
    bits = (2 ** torch.arange(n_bits, device=device, dtype=torch.long))

    sums = torch.zeros(n_buckets, hidden_size, device=device, dtype=torch.float32)
    counts = torch.zeros(n_buckets, device=device, dtype=torch.float32)
    global_sum = torch.zeros(hidden_size, device=device, dtype=torch.float32)
    global_cnt = 0

    def hook(_mod, args, output):
        nonlocal global_cnt
        h_in = args[0].detach().float().reshape(-1, hidden_size)
        h_out = (output[0] if isinstance(output, tuple) else output).detach().float().reshape(-1, hidden_size)
        delta = h_out - h_in
        signs = (torch.matmul(h_in, proj) >= 0).long()
        idx = (signs * bits).sum(dim=-1)
        sums.index_add_(0, idx, delta)
        counts.index_add_(0, idx, torch.ones(idx.shape[0], device=device, dtype=torch.float32))
        global_sum.add_(delta.sum(dim=0))
        global_cnt += int(idx.shape[0])

    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    try:
        with torch.no_grad():
            for p in CALIB_PROMPTS:
                rendered = render_prompt(tokenizer, p)
                inp = tokenizer(rendered, return_tensors="pt").to(device)
                model(**inp, use_cache=False)
    finally:
        handle.remove()

    global_mean = global_sum / max(1, global_cnt)
    used_buckets = int((counts > 0).sum().item())
    table = torch.where(
        counts.unsqueeze(-1) > 0,
        sums / counts.clamp_min(1.0).unsqueeze(-1),
        global_mean.unsqueeze(0).expand(n_buckets, -1),
    )
    return proj, table, used_buckets


def eval_variant(model, tokenizer, name: str) -> Dict[str, Any]:
    verdicts: Counter = Counter()
    invalid_json = 0
    repeat_loops = 0
    mean_ps: List[float] = []
    min_ps: List[float] = []
    mean_hs: List[float] = []
    samples: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for cat, q in EVAL_20:
        res = model.think_and_answer(tokenizer, q, max_new_tokens=96, allow_retry=False)
        tr = res["trace"]
        v = tr.get("verdict", "UNKNOWN")
        verdicts[v] += 1
        crit = tr.get("critique", "")
        if "invalid_json" in crit:
            invalid_json += 1
        if "repeat_loop_detected" in crit:
            repeat_loops += 1
        mean_ps.append(float(tr.get("mean_prob", 0.0)))
        min_ps.append(float(tr.get("min_prob", 0.0)))
        mean_hs.append(float(tr.get("mean_entropy", 0.0)))
        if len(samples) < 4:
            samples.append({"cat": cat, "verdict": v, "crit": crit, "final": res["final"][:120]})

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "variant": name,
        "elapsed_sec": elapsed,
        "verdicts": dict(verdicts),
        "ACCEPT": verdicts["ACCEPT"],
        "ABSTAIN": verdicts["ABSTAIN"],
        "REVISE": verdicts["REVISE"],
        "REJECT": verdicts["REJECT"],
        "invalid_json": invalid_json,
        "repeat_loops": repeat_loops,
        "mean_p": round(sum(mean_ps) / max(1, len(mean_ps)), 3),
        "min_p": round(sum(min_ps) / max(1, len(min_ps)), 3),
        "H_mean": round(sum(mean_hs) / max(1, len(mean_hs)), 3),
        "samples": samples,
    }


def main() -> int:
    sys.path.insert(0, str(MODEL_DIR))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {MODEL_DIR} ...")
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
        trust_remote_code=True,
    ).to("cuda")
    model.eval()
    device = next(model.parameters()).device

    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s on {torch.cuda.get_device_name(0)}")

    # Phase 1: Objective residual scan across all 22 layers
    t_scan = time.perf_counter()
    layer_stats, returns_tuple = scan_layers(model, tok, device)
    scan_sec = round(time.perf_counter() - t_scan, 2)
    sorted_layers = sorted(layer_stats, key=lambda x: (x["mean_cos"], -x["std_delta_norm"]), reverse=True)

    print(f"\n=== PHASE 1: RESIDUAL SCAN (36 prompts, {scan_sec}s, returns_tuple={returns_tuple}) ===")
    for st in sorted_layers[:10]:
        print(
            f"  L{st['layer']:02d} ({st['type']:17s}) | cos={st['mean_cos']:.5f} | "
            f"||d||={st['mean_delta_norm']:.3f} ± {st['std_delta_norm']:.3f} | rel={st['rel_delta']:.4f}"
        )

    # Wave 1: conv / sliding_attention in 10..17
    w1_cands = [s for s in sorted_layers if 10 <= s["layer"] <= 17 and s["type"] in ("conv", "sliding_attention")]
    L1 = w1_cands[0]["layer"]
    # Wave 2: 15..19 excluding L1
    w2_cands = [s for s in sorted_layers if 15 <= s["layer"] <= 19 and s["layer"] != L1]
    L2 = w2_cands[0]["layer"]
    print(f"\nSelected Wave 1 candidate: L{L1} ({layer_stats[L1]['type']}, cos={layer_stats[L1]['mean_cos']:.5f})")
    print(f"Selected Wave 2 candidate: L{L2} ({layer_stats[L2]['type']}, cos={layer_stats[L2]['mean_cos']:.5f})")

    # Phase 2 & 3: Baseline
    print("\n=== PHASE 3: A/B EVALUATION (20 prompts, allow_retry=False) ===")
    baseline = eval_variant(model, tok, "baseline")
    print(
        f"[baseline        ] ACC={baseline['ACCEPT']:2d} ABS={baseline['ABSTAIN']:2d} REV={baseline['REVISE']:2d} "
        f"bad_json={baseline['invalid_json']} loop={baseline['repeat_loops']} | "
        f"mp={baseline['mean_p']} minp={baseline['min_p']} H={baseline['H_mean']} | {baseline['elapsed_sec']}s"
    )

    variants = [baseline]

    # Wave 1: L1
    proj1, table1, used1 = build_binary_table(model, tok, device, L1, n_bits=10)
    print(f"Built 10-bit binary table for L{L1}: {used1}/1024 active buckets")
    orig_l1 = model.model.layers[L1]
    try:
        for label, alpha in [(f"L{L1}_binary_a05", 0.5), (f"L{L1}_binary_a10", 1.0), (f"L{L1}_skip_a00", 0.0)]:
            model.model.layers[L1] = BinaryTableLayer(proj1, table1, alpha=alpha, returns_tuple=returns_tuple)
            res = eval_variant(model, tok, label)
            variants.append(res)
            print(
                f"[{label:16s}] ACC={res['ACCEPT']:2d} ABS={res['ABSTAIN']:2d} REV={res['REVISE']:2d} "
                f"bad_json={res['invalid_json']} loop={res['repeat_loops']} | "
                f"mp={res['mean_p']} minp={res['min_p']} H={res['H_mean']} | {res['elapsed_sec']}s"
            )
    finally:
        model.model.layers[L1] = orig_l1

    # Stop rule check on L1_binary_a05 (>15% = >3 prompts increase in ABSTAIN or invalid_json)
    l1_a05 = next(v for v in variants if v["variant"] == f"L{L1}_binary_a05")
    d_abs = l1_a05["ABSTAIN"] - baseline["ABSTAIN"]
    d_json = l1_a05["invalid_json"] - baseline["invalid_json"]
    stop_rule_triggered = (d_abs > 3) or (d_json > 3)
    print(
        f"\nSTOP RULE CHECK on L{L1}_binary_a05: delta_ABSTAIN={d_abs:+d} ({100*d_abs/20:+.1f}%), "
        f"delta_invalid_json={d_json:+d} ({100*d_json/20:+.1f}%) -> "
        f"{'TRIGGERED (stopping before Wave 2)' if stop_rule_triggered else 'PASSED (proceeding to Wave 2)'}"
    )

    used2 = None
    if not stop_rule_triggered:
        proj2, table2, used2 = build_binary_table(model, tok, device, L2, n_bits=10)
        print(f"Built 10-bit binary table for L{L2}: {used2}/1024 active buckets")
        orig_l2 = model.model.layers[L2]
        try:
            for label, alpha in [(f"L{L2}_binary_a05", 0.5), (f"L{L2}_binary_a10", 1.0)]:
                model.model.layers[L2] = BinaryTableLayer(proj2, table2, alpha=alpha, returns_tuple=returns_tuple)
                res = eval_variant(model, tok, label)
                variants.append(res)
                print(
                    f"[{label:16s}] ACC={res['ACCEPT']:2d} ABS={res['ABSTAIN']:2d} REV={res['REVISE']:2d} "
                    f"bad_json={res['invalid_json']} loop={res['repeat_loops']} | "
                    f"mp={res['mean_p']} minp={res['min_p']} H={res['H_mean']} | {res['elapsed_sec']}s"
                )
        finally:
            model.model.layers[L2] = orig_l2

    report = {
        "model": str(MODEL_DIR),
        "device": torch.cuda.get_device_name(0),
        "returns_tuple": returns_tuple,
        "scan_sec": scan_sec,
        "layer_stats_sorted": sorted_layers,
        "selected": {"L1": L1, "L1_type": layer_stats[L1]["type"], "L1_active_buckets": used1, "L2": L2, "L2_type": layer_stats[L2]["type"], "L2_active_buckets": used2},
        "stop_rule": {"delta_abstain": d_abs, "delta_invalid_json": d_json, "triggered": stop_rule_triggered},
        "variants": variants,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
