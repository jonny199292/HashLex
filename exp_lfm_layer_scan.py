"""Layer-by-layer redundancy scan for LiquidAI/LFM3-1.7B.

Measures KL divergence KL(p_base || p_poked) on last-token logits when:
  - MLP only (`feed_forward`) is zeroed
  - Whole layer (operator + `feed_forward`) is bypassed

Then tests physically skipping the top-2 and top-3 most redundant middle
layers together by generating short answers on 3 prompts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"G:\ai-models\LFM3-1.7B"
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_layer_scan.json")

SCAN_PROMPTS: List[Tuple[str, str]] = [
    ("cpu", "What is a CPU? Answer in one short sentence."),
    ("alphabet", "List the English alphabet from A to Z separated by spaces."),
    ("greeting", "Hello! Who are you in one short sentence?"),
]


def format_prompt(tok, text: str) -> str:
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def attach_zero_mlp(layer):
    def _h(_m, _i, out):
        return (torch.zeros_like(out[0]),) + out[1:] if isinstance(out, tuple) else torch.zeros_like(out)

    return layer.feed_forward.register_forward_hook(_h)


def attach_bypass_layer(layer):
    # Return the layer's input hidden_states unchanged (pure identity skip).
    def _h(_m, args, kwargs, out):
        h_in = args[0] if args else kwargs.get("hidden_states")
        if h_in is None:
            return out
        return (h_in,) + out[1:] if isinstance(out, tuple) else h_in

    return layer.register_forward_hook(_h, with_kwargs=True)


def kl_div(base_logits: torch.Tensor, poked_logits: torch.Tensor) -> float:
    p = F.softmax(base_logits.float(), dim=-1).clamp_min(1e-12)
    log_p = torch.log(p)
    log_q = F.log_softmax(poked_logits.float(), dim=-1)
    return float((p * (log_p - log_q)).sum().item())


def gen_short(model, tok, inputs, max_new_tokens: int = 32) -> str:
    in_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=False,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
    return tok.decode(out[0, in_len:], skip_special_tokens=True).strip()


def main() -> int:
    print(f"python: {sys.version.split()[0]} | torch: {torch.__version__} | transformers: {transformers.__version__}")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to("cuda").eval()
    print(f"loaded in {time.perf_counter() - t0:.2f}s")

    encoded = {
        label: tok(format_prompt(tok, text), return_tensors="pt").to("cuda")
        for label, text in SCAN_PROMPTS
    }

    # Baseline logits + short generations
    base_logits: Dict[str, torch.Tensor] = {}
    base_gen: Dict[str, str] = {}
    with torch.no_grad():
        for label, inp in encoded.items():
            base_logits[label] = model(**inp, use_cache=False).logits[0, -1].detach()
            base_gen[label] = gen_short(model, tok, inp, 32)

    print("\n=== BASELINE ===")
    for label, txt in base_gen.items():
        print(f"  {label:10s}: {txt}")

    n_layers = len(model.model.layers)
    rows = []
    print("\n=== LAYER-BY-LAYER REDUNDANCY (avg KL over 3 prompts; lower = safer to prune) ===")
    print("Idx  Type               MLP_KL    Layer_KL  Top1_Keep")
    print("---  -----------------  --------  --------  ---------")
    for i in range(n_layers):
        layer = model.model.layers[i]
        ltype = model.config.layer_types[i]

        # MLP-only zero
        h = attach_zero_mlp(layer)
        try:
            with torch.no_grad():
                mlp_kls = [
                    kl_div(base_logits[lbl], model(**inp, use_cache=False).logits[0, -1])
                    for lbl, inp in encoded.items()
                ]
        finally:
            h.remove()

        # Whole-layer bypass
        h = attach_bypass_layer(layer)
        try:
            with torch.no_grad():
                lay_kls = []
                top1_ok = 0
                for lbl, inp in encoded.items():
                    q = model(**inp, use_cache=False).logits[0, -1]
                    lay_kls.append(kl_div(base_logits[lbl], q))
                    if int(q.argmax().item()) == int(base_logits[lbl].argmax().item()):
                        top1_ok += 1
        finally:
            h.remove()

        row = {
            "idx": i,
            "type": ltype,
            "mlp_kl": round(sum(mlp_kls) / len(mlp_kls), 5),
            "layer_kl": round(sum(lay_kls) / len(lay_kls), 5),
            "top1_keep": f"{top1_ok}/{len(encoded)}",
        }
        rows.append(row)
        print(f"{i:3d}  {ltype:17s}  {row['mlp_kl']:8.4f}  {row['layer_kl']:8.4f}  {row['top1_keep']}")

    # Exclude edge layers 0 and 22, 23 (critical input/output alignment)
    mid_candidates = [r for r in rows if r["idx"] not in (0, n_layers - 2, n_layers - 1)]
    mid_ranked = sorted(mid_candidates, key=lambda r: r["layer_kl"])
    top5 = mid_ranked[:5]
    print("\n=== TOP-5 MOST REDUNDANT MIDDLE LAYERS (whole-layer bypass) ===")
    for r in top5:
        print(f"  layer {r['idx']:2d} ({r['type']:17s}): layer_kl={r['layer_kl']:.4f}, mlp_kl={r['mlp_kl']:.4f}, top1={r['top1_keep']}")

    combos = {}
    for k in (2, 3):
        idxs = sorted(r["idx"] for r in mid_ranked[:k])
        handles = [attach_bypass_layer(model.model.layers[i]) for i in idxs]
        try:
            gens = {lbl: gen_short(model, tok, inp, 32) for lbl, inp in encoded.items()}
        finally:
            for h in handles:
                h.remove()
        print(f"\n=== COMBINED SKIP TOP-{k}: layers {idxs} ===")
        for lbl, txt in gens.items():
            print(f"  {lbl:10s}: {txt}")
        combos[f"top{k}"] = {"layers": idxs, "generations": gens}

    # Also test skipping top-2 MLP-only if whole-layer skip hurts
    mlp_ranked = sorted(mid_candidates, key=lambda r: r["mlp_kl"])
    print("\n=== TOP-5 MOST REDUNDANT MIDDLE MLPs ===")
    for r in mlp_ranked[:5]:
        print(f"  layer {r['idx']:2d} ({r['type']:17s}): mlp_kl={r['mlp_kl']:.4f}, layer_kl={r['layer_kl']:.4f}")

    report = {
        "model": MODEL_DIR,
        "num_layers": n_layers,
        "baseline": base_gen,
        "layers": rows,
        "top5_redundant_layers": top5,
        "top5_redundant_mlps": mlp_ranked[:5],
        "combined_skips": combos,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
