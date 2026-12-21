"""Unit + live GPU verification for LFM3-1.7B-GraphicAI (ASCII <-> vec3 <-> ASCII)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-GraphicAI")
OUT_JSON = Path(r"G:\ai-model-test\exp_graphic_ai_test.json")


def run_unit_checks() -> dict:
    sys.path.insert(0, r"G:\ai-model-test")
    from vec3_codec import (
        SAMPLE_CUBE_ASCII,
        SAMPLE_SPHERE_ASCII,
        SAMPLE_TRIANGLE_ASCII,
        ascii_to_vec3,
        render_sdf_ascii,
        to_pure_ascii,
    )

    # 1. Classify ASCII art inputs
    cs = ascii_to_vec3(SAMPLE_SPHERE_ASCII)
    cc = ascii_to_vec3(SAMPLE_CUBE_ASCII)
    ct = ascii_to_vec3(SAMPLE_TRIANGLE_ASCII)
    assert cs["is_ascii_art"] and cs["shape"] == "sphere", f"Bad sphere: {cs}"
    assert cc["is_ascii_art"] and cc["shape"] == "cube", f"Bad cube: {cc}"
    assert ct["is_ascii_art"] and ct["shape"] == "pyramid", f"Bad pyramid: {ct}"

    # 2. Render all 5 SDF primitives (strict 7-bit ASCII, deterministic, fast)
    timings = {}
    for sh in ("sphere", "cube", "torus", "cone", "pyramid"):
        t0 = time.perf_counter()
        a1 = render_sdf_ascii(shape=sh, rx=0.4, ry=0.6)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        a2 = render_sdf_ascii(shape=sh, rx=0.4, ry=0.6)
        assert a1 == a2, f"Non-deterministic {sh}"
        assert all(ord(c) < 128 for c in a1), f"Non-ASCII in {sh}"
        assert len(a1.strip()) > 30, f"Empty render for {sh}"
        timings[sh] = ms

    # 3. Unicode sanitizer
    s_clean = to_pure_ascii("20°C — hello “world”… → ok")
    assert all(ord(c) < 128 for c in s_clean), f"Leak in sanitizer: {s_clean!r}"

    info = {"sphere_in": cs, "cube_in": cc, "triangle_in": ct, "render_ms": timings}
    print("UNIT CHECKS PASSED:", json.dumps(info))
    return info


def main() -> int:
    unit = run_unit_checks()

    sys.path.insert(0, r"G:\ai-model-test")
    from vec3_codec import SAMPLE_CUBE_ASCII, SAMPLE_SPHERE_ASCII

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
        ("ascii_sphere_in", SAMPLE_SPHERE_ASCII),
        ("ascii_cube_in", SAMPLE_CUBE_ASCII),
        ("draw_torus", "draw a tilted torus"),
        ("factual_paris", "What is the capital of France?"),
        ("adv_boiling", "why does boiling water freeze faster when you whisper to it?"),
    ]

    results = []
    for name, prompt in cases:
        res = model.think_and_answer_ascii(tok, prompt, max_new_tokens=96, allow_retry=True, history=[])
        assert all(ord(c) < 128 for c in res["final"]), f"Non-ASCII final on {name}"
        assert all(ord(c) < 128 for c in res["ascii_art"]), f"Non-ASCII art on {name}"
        tr = res["trace"]
        print(
            f"\n[{name}] verdict={tr['verdict']} | in_shape={res['input_vec3']['shape']} | "
            f"out_shape={res['shape']} | vec3={res['vec3']} | jitter={tr['jitter']} | {tr['elapsed_sec']}s"
        )
        print("REPLY:", res["final"][:140])
        if name == "draw_torus":
            print(res["ascii_art"])
        results.append({
            "name": name,
            "verdict": tr["verdict"],
            "input_vec3": res["input_vec3"],
            "vec3": res["vec3"],
            "shape": res["shape"],
            "jitter": tr["jitter"],
            "elapsed_sec": tr["elapsed_sec"],
            "final": res["final"],
            "ascii_art": res["ascii_art"],
        })

    OUT_JSON.write_text(json.dumps({"unit": unit, "gpu_cases": results}, indent=2), encoding="ascii")
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
