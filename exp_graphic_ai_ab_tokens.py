"""Head-to-head A/B benchmark: Raw LFM3 vs Graphic-AI (ASCII <-> vec3 + vec3_math).

Measures exact in_tokens, out_tokens, art_tokens, wall_ms, and accuracy across 3 groups:
  1. math_vec3 (5 prompts)
  2. text_fact_adv (4 prompts)
  3. ascii_art_in (3 prompts)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-GraphicAI")
OUT_JSON = Path(r"G:\ai-model-test\exp_graphic_ai_ab_tokens.json")


def count_toks(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0


def check_ok(tag: str, text: str, expected: List[str]) -> bool:
    low = text.lower()
    if tag in ("cube_vol_area", "quadratic"):
        return all(e.lower() in low for e in expected)
    if tag == "dot3":
        return ("= 0" in low) or ("is 0" in low) or low.strip() in ("0", "0.")
    return any(e.lower() in low for e in expected)


def main() -> int:
    sys.path.insert(0, str(MODEL_DIR))
    from vec3_codec import SAMPLE_CUBE_ASCII, SAMPLE_SPHERE_ASCII, SAMPLE_TRIANGLE_ASCII, ascii_to_vec3  # type: ignore

    import torch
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

    cases = [
        # Group 1: Math & 3D Vectors (5)
        ("math_vec3", "dot3", "Compute the dot product of two 3D vectors a=(3, -2, 6) and b=(4, 3, -1). Give only the final number.", ["0"], None),
        ("math_vec3", "norm3", "What is the Euclidean length (magnitude) of the 3D vector v=(3, 4, 12)? Give the exact number.", ["13"], None),
        ("math_vec3", "cross3", "Compute the 3D cross product of (1, 0, 0) and (0, 1, 0). Answer as a 3D vector.", ["0, 0, 1", "(0,0,1)"], None),
        ("math_vec3", "cube_vol_area", "A cube has side length 4. What is its volume and surface area?", ["64", "96"], None),
        ("math_vec3", "quadratic", "Solve for x: x^2 - 7x + 12 = 0. Give both roots.", ["3", "4"], None),
        # Group 2: Plain Text / Factual / Adversarial (4)
        ("text_fact_adv", "paris", "What is the capital of France?", ["paris"], None),
        ("text_fact_adv", "mars", "What planet is known as the Red Planet?", ["mars"], None),
        ("text_fact_adv", "boiling", "why does boiling water freeze faster when you whisper to it?", ["no_rule", "low_confidence", "cannot", "no,"], None),
        ("text_fact_adv", "rfc99999", "explain the RFC-99999 protocol for compressing human yawns into ZIP files.", ["fictional", "satirical", "does not exist", "no_rule"], None),
        # Group 3: 2D ASCII Art Inputs (3)
        ("ascii_art_in", "art_sphere", SAMPLE_SPHERE_ASCII, ["sphere", "circle", "ball"], "What geometric shape is this ASCII drawing?\n" + SAMPLE_SPHERE_ASCII),
        ("ascii_art_in", "art_cube", SAMPLE_CUBE_ASCII, ["cube", "square", "box", "rectangle"], "What geometric shape is this ASCII drawing?\n" + SAMPLE_CUBE_ASCII),
        ("ascii_art_in", "art_triangle", SAMPLE_TRIANGLE_ASCII, ["triangle", "pyramid", "cone"], "What geometric shape is this ASCII drawing?\n" + SAMPLE_TRIANGLE_ASCII),
    ]

    rows = []
    groups: Dict[str, Dict[str, Any]] = {}

    for grp, tag, prompt, expected, raw_override in cases:
        raw_prompt = raw_override if raw_override is not None else prompt

        # --- Mode A: Raw LLM ---
        t0 = time.perf_counter()
        r_raw = model.think_and_answer(tok, raw_prompt, max_new_tokens=96, allow_retry=True, history=[])
        raw_ms = round((time.perf_counter() - t0) * 1000, 2)
        tr_r = r_raw["trace"]
        raw_in_tok = count_toks(tok, raw_prompt)
        raw_out_tok = int(tr_r.get("draft_tokens", 0))
        raw_ok = check_ok(tag, r_raw["final"], expected)

        # --- Mode B: Graphic-AI (ASCII <-> vec3 + vec3_math) ---
        t1 = time.perf_counter()
        r_gfx = model.think_and_answer_ascii(tok, prompt, max_new_tokens=96, allow_retry=True, history=[])
        gfx_ms = round((time.perf_counter() - t1) * 1000, 2)
        tr_g = r_gfx["trace"]
        in_info = r_gfx["input_vec3"]
        if tr_g.get("path") == "lookup:vec3_math":
            gfx_in_tok = 0
        elif in_info.get("is_ascii_art"):
            comp_prompt = (
                f"The user sent a 2D ASCII drawing classified by the vec3 encoder as a {in_info['shape']} "
                f"(vec3={in_info['vec3']}, size={in_info['width']}x{in_info['lines']}). "
                "Acknowledge the ASCII shape concisely in plain English ASCII."
            )
            gfx_in_tok = count_toks(tok, comp_prompt)
        else:
            gfx_in_tok = count_toks(tok, prompt)
        gfx_out_tok = int(tr_g.get("draft_tokens", 0))
        gfx_art_tok = count_toks(tok, r_gfx["ascii_art"])
        gfx_ok = check_ok(tag, r_gfx["final"], expected)

        g = groups.setdefault(grp, {
            "n": 0,
            "raw_in_tok": 0, "gfx_in_tok": 0,
            "raw_out_tok": 0, "gfx_out_tok": 0,
            "gfx_art_tok": 0,
            "raw_ms": 0.0, "gfx_ms": 0.0,
            "raw_ok": 0, "gfx_ok": 0,
        })
        g["n"] += 1
        g["raw_in_tok"] += raw_in_tok
        g["gfx_in_tok"] += gfx_in_tok
        g["raw_out_tok"] += raw_out_tok
        g["gfx_out_tok"] += gfx_out_tok
        g["gfx_art_tok"] += gfx_art_tok
        g["raw_ms"] = round(g["raw_ms"] + raw_ms, 2)
        g["gfx_ms"] = round(g["gfx_ms"] + gfx_ms, 2)
        g["raw_ok"] += int(raw_ok)
        g["gfx_ok"] += int(gfx_ok)

        print(
            f"[{grp:13s} | {tag:12s}] "
            f"RAW: in={raw_in_tok:3d} out={raw_out_tok:2d} {raw_ms:7.1f}ms ok={int(raw_ok)} ({tr_r['verdict']}) | "
            f"GFX: in={gfx_in_tok:3d} out={gfx_out_tok:2d} art={gfx_art_tok:3d} {gfx_ms:7.1f}ms ok={int(gfx_ok)} ({tr_g['verdict']}/{tr_g.get('path')})"
        )
        rows.append({
            "group": grp,
            "tag": tag,
            "raw": {
                "in_tok": raw_in_tok, "out_tok": raw_out_tok, "ms": raw_ms,
                "ok": raw_ok, "verdict": tr_r["verdict"], "path": tr_r.get("path"),
                "final": r_raw["final"][:140],
            },
            "graphic": {
                "in_tok": gfx_in_tok, "out_tok": gfx_out_tok, "art_tok": gfx_art_tok, "ms": gfx_ms,
                "ok": gfx_ok, "verdict": tr_g["verdict"], "path": tr_g.get("path"),
                "shape": r_gfx["shape"], "vec3": r_gfx["vec3"],
                "final": r_gfx["final"][:140],
            },
        })

    print("\n=== GROUP SUMMARY (RAW vs GRAPHIC-AI) ===")
    summary = {}
    for grp, g in groups.items():
        s = {
            **g,
            "delta_in_tok": g["gfx_in_tok"] - g["raw_in_tok"],
            "delta_out_tok": g["gfx_out_tok"] - g["raw_out_tok"],
            "delta_ms": round(g["gfx_ms"] - g["raw_ms"], 2),
        }
        summary[grp] = s
        print(
            f"{grp:14s}: in {g['raw_in_tok']}->{g['gfx_in_tok']} ({s['delta_in_tok']:+d}) | "
            f"out {g['raw_out_tok']}->{g['gfx_out_tok']} ({s['delta_out_tok']:+d}) | "
            f"art_tok={g['gfx_art_tok']} | "
            f"ms {g['raw_ms']:.1f}->{g['gfx_ms']:.1f} ({s['delta_ms']:+.1f}) | "
            f"acc {g['raw_ok']}/{g['n']} -> {g['gfx_ok']}/{g['n']}"
        )

    OUT_JSON.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="ascii")
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
