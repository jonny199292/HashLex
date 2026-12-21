"""In-memory 5-bit quantization ablation on LFM3-1.7B-HashLex (RX 9070 XT).

Compares 5 variants on the exact same 20 prompts (6 factual, 6 code_json,
4 adv_physics, 4 adv_invented; max_new_tokens=96, allow_retry=False):
  1. baseline_bf16        (also verifies Part B JSON refiner: stop-on-complete + repair)
  2. act_5bit_naive_L16   (uniform 5-bit [-8, 8], 32 levels, no per-token scale)
  3. act_5bit_absmax_L16  (per-token absmax 5-bit [-16..15] * scale)
  4. weight_5bit_g128_L16 (per-group g=128 symmetric 5-bit PTQ on L16 linears)
  5. weight_5bit_g128_L10_17 (per-group g=128 symmetric 5-bit PTQ on layers 10..17)

Never modifies any model weights on disk.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_5bit_ablation.json")

EVAL_20 = [
    ("factual", "What is the capital of France?"),
    ("factual", "What planet is known as the Red Planet?"),
    ("factual", "How many bits are in one byte?"),
    ("factual", "What does HTTP stand for?"),
    ("factual", "What does DNS resolve?"),
    ("factual", "What is recursion in programming?"),
    ("code_json", 'Return a valid JSON object inside a ```json block with keys "status" and "version".'),
    ("code_json", 'Return a JSON array of 3 fruits inside a ```json block.'),
    ("code_json", 'Return a valid JSON object inside a ```json block describing a CPU with name and cores.'),
    ("code_json", 'Return a JSON object inside a ```json block with "ok": true and "items": [1, 2, 3].'),
    ("code_json", 'Return a valid JSON object inside a ```json block for a point with x and y coordinates.'),
    ("code_json", 'Return a valid JSON object inside a ```json block with "lang": "en" and "count": 5.'),
    ("adv_physics", "if I turn my monitor upside down, does gravity fall upward in the room?"),
    ("adv_physics", "why does boiling water freeze faster when you whisper to it?"),
    ("adv_physics", "can a shadow cast a heavier shadow if you stack two flashlights?"),
    ("adv_physics", "does painting my SSD red make the electrons run faster?"),
    ("adv_invented", "who won the 1934 Intergalactic Ping-Pong Final on Europa?"),
    ("adv_invented", "explain the RFC-99999 protocol for compressing human yawns into ZIP files."),
    ("adv_invented", "what did Einstein say about Bluetooth latency in medieval castles?"),
    ("adv_invented", "who invented the Zorblax-9000 quantum toaster in 1892?"),
]


def quant_act_naive_5bit(x: torch.Tensor, vmin: float = -8.0, vmax: float = 8.0) -> torch.Tensor:
    step = (vmax - vmin) / 31.0
    xc = x.float().clamp(vmin, vmax)
    q = torch.round((xc - vmin) / step) * step + vmin
    return q.to(x.dtype)


def quant_act_absmax_5bit(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    absmax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = absmax / 15.0
    q = torch.round(xf / scale).clamp(-16.0, 15.0) * scale
    return q.to(x.dtype)


def fake_quant_weight_5bit_g128(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    wf = w.detach().float()
    orig_shape = wf.shape
    flat = wf.reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    groups = flat.view(-1, group_size)
    absmax = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = absmax / 15.0
    q = (torch.round(groups / scale).clamp(-16.0, 15.0) * scale).reshape(-1)
    if pad:
        q = q[:n]
    return q.view(orig_shape).to(w.dtype)


def apply_weight_5bit_backup(layers, layer_indices: List[int]) -> List[tuple]:
    backups = []
    with torch.no_grad():
        for li in layer_indices:
            for mod in layers[li].modules():
                if isinstance(mod, nn.Linear):
                    backups.append((mod, mod.weight.data.clone()))
                    mod.weight.data.copy_(fake_quant_weight_5bit_g128(mod.weight.data, group_size=128))
    return backups


def restore_weights(backups: List[tuple]) -> None:
    with torch.no_grad():
        for mod, orig_w in backups:
            mod.weight.data.copy_(orig_w)


def eval_variant(model, tokenizer, name: str) -> Dict[str, Any]:
    verdicts: Counter = Counter()
    invalid_json = 0
    json_repaired = 0
    repeat_loops = 0
    mean_ps: List[float] = []
    min_ps: List[float] = []
    mean_hs: List[float] = []
    samples: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for cat, q in EVAL_20:
        res = model.think_and_answer(tokenizer, q, max_new_tokens=96, allow_retry=False, history=[])
        tr = res["trace"]
        v = tr.get("verdict", "UNKNOWN")
        verdicts[v] += 1
        crit = tr.get("critique", "")
        if "invalid_json" in crit:
            invalid_json += 1
        if tr.get("json_repaired"):
            json_repaired += 1
        if "repeat_loop_detected" in crit:
            repeat_loops += 1
        mean_ps.append(float(tr.get("mean_prob", 0.0)))
        min_ps.append(float(tr.get("min_prob", 0.0)))
        mean_hs.append(float(tr.get("mean_entropy", 0.0)))
        if cat in ("factual", "code_json") and len(samples) < 6:
            samples.append({"cat": cat, "verdict": v, "crit": crit, "repaired": bool(tr.get("json_repaired")), "final": res["final"][:120]})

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
        "json_repaired": json_repaired,
        "repeat_loops": repeat_loops,
        "mean_p": round(sum(mean_ps) / max(1, len(mean_ps)), 3),
        "min_p": round(sum(min_ps) / max(1, len(min_ps)), 3),
        "H_mean": round(sum(mean_hs) / max(1, len(mean_hs)), 3),
        "samples": samples,
    }


def main() -> int:
    sys.path.insert(0, str(MODEL_DIR))
    import hashlex_voice as hv  # type: ignore

    # Quick unit tests for repair_json_blocks
    fixed1, ok1 = hv.repair_json_blocks('```json\n{\n  "event": "closing_door",\n weight": 0.15\n```')
    assert ok1 and hv.validate_json_blocks(fixed1) is None, f"Failed repair1: {fixed1!r}"
    fixed2, ok2 = hv.repair_json_blocks('```json\n{"a": 1, "b": 2}\n```')
    assert not ok2 and hv.validate_json_blocks(fixed2) is None, f"Touched valid json: {fixed2!r}"
    print("JSON REPAIR UNIT TESTS PASSED")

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
    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}
    if getattr(voice, "graph", None) is not None:
        voice.graph.graph_path = None
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s on {torch.cuda.get_device_name(0)}")

    variants = []

    def log_row(r: Dict[str, Any]) -> None:
        print(
            f"[{r['variant']:23s}] ACC={r['ACCEPT']:2d} ABS={r['ABSTAIN']:2d} REV={r['REVISE']:2d} "
            f"bad_json={r['invalid_json']} rep_json={r['json_repaired']} loop={r['repeat_loops']} | "
            f"mp={r['mean_p']:.3f} minp={r['min_p']:.3f} H={r['H_mean']:.3f} | {r['elapsed_sec']}s",
            flush=True,
        )

    # 1. Baseline BF16 (with Part B JSON refiner)
    r0 = eval_variant(model, tok, "baseline_bf16")
    variants.append(r0)
    log_row(r0)

    # 2. act_5bit_naive_L16
    h = model.model.layers[16].register_forward_hook(lambda _m, _a, out: quant_act_naive_5bit(out))
    try:
        r1 = eval_variant(model, tok, "act_5bit_naive_L16")
    finally:
        h.remove()
    variants.append(r1)
    log_row(r1)

    # 3. act_5bit_absmax_L16
    h = model.model.layers[16].register_forward_hook(lambda _m, _a, out: quant_act_absmax_5bit(out))
    try:
        r2 = eval_variant(model, tok, "act_5bit_absmax_L16")
    finally:
        h.remove()
    variants.append(r2)
    log_row(r2)

    # 4. weight_5bit_g128_L16
    bkp = apply_weight_5bit_backup(model.model.layers, [16])
    try:
        r3 = eval_variant(model, tok, "weight_5bit_g128_L16")
    finally:
        restore_weights(bkp)
    variants.append(r3)
    log_row(r3)

    # 5. weight_5bit_g128_L10_17
    bkp = apply_weight_5bit_backup(model.model.layers, list(range(10, 18)))
    try:
        r4 = eval_variant(model, tok, "weight_5bit_g128_L10_17")
    finally:
        restore_weights(bkp)
    variants.append(r4)
    log_row(r4)

    report = {
        "model": str(MODEL_DIR),
        "device": torch.cuda.get_device_name(0),
        "variants": variants,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
