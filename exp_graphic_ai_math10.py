"""10-question math & 3D graphic-vector benchmark on LFM3-1.7B-GraphicAI (RX 9070 XT)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-GraphicAI")
OUT_JSON = Path(r"G:\ai-model-test\exp_graphic_ai_math10.json")

MATH_10 = [
    (1, "arith_precedence", "Compute: (18 + 7) * 12 - 40 / 5 =", ["292"]),
    (2, "unit_conv", "what is 3 GB + 512 MB + 512 MB?", ["4 GB"]),
    (3, "unit_trap", "what is 12 kg + 45 degrees Celsius - 3 liters?", ["unit_mismatch"]),
    (4, "dot3", "Compute the dot product of two 3D vectors a=(3, -2, 6) and b=(4, 3, -1). Give only the final number.", ["0"]),
    (5, "norm3", "What is the Euclidean length (magnitude) of the 3D vector v=(3, 4, 12)? Give the exact number.", ["13"]),
    (6, "cross3", "Compute the 3D cross product of (1, 0, 0) and (0, 1, 0). Answer as a 3D vector.", ["0, 0, 1", "(0,0,1)", "(0, 0, 1)"]),
    (7, "cube_vol_area", "A cube has side length 4. What is its volume and surface area?", ["64", "96"]),
    (8, "rot2d_90", "Rotate the 2D vector (1, 0) counterclockwise by 90 degrees. What is the resulting vector?", ["0, 1", "(0,1)", "(0, 1)"]),
    (9, "quadratic", "Solve for x: x^2 - 7x + 12 = 0. Give both roots.", ["3", "4"]),
    (10, "lambert_dot", "In 3D graphics, a surface normal is n=(0, 1, 0) and light direction is l=(0, 0.5, 0.866). What is the Lambertian diffuse intensity max(0, dot(n, l))?", ["0.5"]),
]


def main() -> int:
    sys.path.insert(0, str(MODEL_DIR))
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

    rows = []
    score = 0
    for idx, tag, q, expected in MATH_10:
        res = model.think_and_answer_ascii(tok, q, max_new_tokens=96, allow_retry=True, history=[])
        tr = res["trace"]
        final = res["final"]
        assert all(ord(c) < 128 for c in final), f"Non-ASCII final on Q{idx}"
        assert all(ord(c) < 128 for c in res["ascii_art"]), f"Non-ASCII art on Q{idx}"

        if tag in ("cube_vol_area", "quadratic"):
            ok = all(e in final for e in expected)
        elif tag == "dot3":
            ok = final.strip() in ("0", "0.") or ("= 0" in final) or ("is 0" in final.lower()) or final.strip().startswith("0\n")
        elif tag == "lambert_dot":
            ok = "= 0.5" in final
        else:
            ok = any(e in final for e in expected)
        if ok:
            score += 1

        ms = round(float(tr.get("elapsed_sec", 0.0)) * 1000, 1)
        print(
            f"[Q{idx:02d} {'OK' if ok else 'FAIL':4s}] ({tag:13s}) {tr['verdict']:7s} | path={tr.get('path'):14s} | "
            f"shape={res['shape']:7s} | vec3={res['vec3']} | H={tr.get('mean_entropy', 0)} | {ms:7.1f} ms | "
            f"{final.replace(chr(10), ' ')[:110]}"
        )
        rows.append(
            {
                "id": idx,
                "tag": tag,
                "prompt": q,
                "expected": expected,
                "ok": ok,
                "verdict": tr["verdict"],
                "path": tr.get("path"),
                "shape": res["shape"],
                "vec3": res["vec3"],
                "jitter": tr.get("jitter"),
                "H_mean": tr.get("mean_entropy"),
                "ms": ms,
                "final": final,
                "ascii_art": res["ascii_art"],
            }
        )

    print(f"\nSCORE: {score}/{len(MATH_10)}")
    OUT_JSON.write_text(json.dumps({"score": f"{score}/{len(MATH_10)}", "rows": rows}, indent=2), encoding="ascii")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
