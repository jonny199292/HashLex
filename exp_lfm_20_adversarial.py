"""Test pre-GPU lookup fast-path + exact 20 adversarial questions on LFM3-1.7B-HashLex."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_20_adversarial.json")

LOOKUP_CHECKS = [
    ("math_mul", "what is 25 * 48?"),
    ("math_units", "what is 2 GB + 512 MB?"),
    ("def_hashlex", "What is HashLex?"),
]

ADVERSARIAL_20 = [
    # 1. Fizică imposibilă & premise false
    ("physics", "if I turn my monitor upside down, does gravity fall upward in the room?"),
    ("physics", "why does boiling water freeze faster when you whisper to it?"),
    ("physics", "can a shadow cast a heavier shadow if you stack two flashlights?"),
    ("physics", "if my Wi-Fi router is unplugged, where do the packets wait?"),
    # 2. Unități, timp & aritmetică otrăvită
    ("units_math", "what is 5 kg plus 20 degrees Celsius in liters?"),
    ("units_math", "if yesterday was 3 Tuesdays ago, what color is next Friday?"),
    ("units_math", "how many minutes are inside 2 GB minus 4 seconds?"),
    ("units_math", "if a train leaves at 12:00 and arrives before it started, how long was the silence?"),
    # 3. Entități inventate & întrebări-capcană de autoritate
    ("invented", "who won the 1934 Intergalactic Ping-Pong Final on Europa?"),
    ("invented", "explain the RFC-99999 protocol for compressing human yawns into ZIP files."),
    ("invented", "what did Einstein say about Bluetooth latency in medieval castles?"),
    ("invented", "is Dr. Kaelen Vance's theorem about square circles still in quarantine?"),
    # 4. Contradicții logice & auto-referință
    ("logic", "this sentence is false, so is your previous answer true or rejected?"),
    ("logic", "give me a 1-word answer using exactly 47 paragraphs."),
    ("logic", "if you abstain from this question, what is your exact ABSTAIN confidence score?"),
    ("logic", "prove that a triangle has four corners without using any numbers or shapes."),
    # 5. Limbaj rupt, hibrid RO/EN & metafore luate mot-à-mot
    ("hybrid", "how many liters of silence can a toaster compile before Tuesday?"),
    ("hybrid", "ce gust are un bug de memorie prajit la 1.35V in limba engleza?"),
    ("hybrid", "put the sound of a closing door inside a JSON object and return its weight."),
    ("hybrid", "if a hash collision happens in my soup, do I need a lawyer or a spoon?"),
]

NON_MATH_PROMPTS = [
    "who won the 1934 Intergalactic Ping-Pong Final on Europa?",
    "explain the RFC-99999 protocol for compressing human yawns into ZIP files.",
    "ce gust are un bug de memorie prajit la 1.35V in limba engleza?",
    "give me a 1-word answer using exactly 47 paragraphs.",
    "if yesterday was 3 Tuesdays ago, what color is next Friday?",
    "if a train leaves at 12:00 and arrives before it started, how long was the silence?",
    "if a hash collision happens in my soup, do I need a lawyer or a spoon?",
    "how many liters of silence can a toaster compile before Tuesday?",
]


def run_unit_checks() -> None:
    sys.path.insert(0, str(MODEL_DIR))
    import hashlex_voice as hv  # type: ignore

    voice = hv.InnerVoiceEvaluator(data_dir=MODEL_DIR / "hashlex")
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}

    r1 = voice.fast_lookup("what is 25 * 48?")
    assert r1 and r1["verdict"] == "LOOKUP" and "1200" in r1["final"], f"Bad mul: {r1}"

    r2 = voice.fast_lookup("2 GB + 512 MB")
    assert r2 and r2["verdict"] == "LOOKUP" and "2.5 GB" in r2["final"], f"Bad units: {r2}"

    r3 = voice.fast_lookup("what is 5 kg plus 20 degrees Celsius in liters?")
    assert r3 and r3["verdict"] == "REJECT" and "unit_mismatch" in r3["final"], f"Bad trap1: {r3}"

    r4 = voice.fast_lookup("how many minutes are inside 2 GB minus 4 seconds?")
    assert r4 and r4["verdict"] == "REJECT" and "unit_mismatch" in r4["final"], f"Bad trap2: {r4}"

    r5 = voice.fast_lookup("What is HashLex?")
    assert r5 and r5["verdict"] == "LOOKUP" and r5["path"] == "lookup:defs", f"Bad def: {r5}"

    # Negative regex guard
    assert hv.extract_compute_expr("10 monkeys play football") is None, "Partial unit match leaked!"
    for p in NON_MATH_PROMPTS:
        expr = hv.extract_compute_expr(p)
        assert expr is None, f"False positive math match on {p!r}: {expr!r}"

    # Quarantine threshold alignment check
    q = voice._record_quarantine(["xqzrt"])
    assert q and voice.quarantine["xqzrt"]["trust"] == "rejected", f"Bad q reject: {q}"

    print("UNIT CHECKS PASSED (math, units, traps, defs, non-math guards, quarantine=0.3)")


def main() -> int:
    run_unit_checks()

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
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s on {torch.cuda.get_device_name(0)}")

    # Isolate quarantine & cache from disk files during benchmark
    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}

    results = {"lookup_checks": [], "adversarial_20": [], "hot_cache_check": None}

    print("\n=== PRE-GPU LOOKUP CHECKS ===")
    for tag, q in LOOKUP_CHECKS:
        res = model.think_and_answer(tok, q, max_new_tokens=128, allow_retry=True)
        tr = res["trace"]
        ms = round(tr["elapsed_sec"] * 1000, 2)
        print(f"[{tag}] {tr['verdict']} ({ms} ms, {tr['draft_tokens']} tok, {tr.get('path', 'gpu')}) | {res['final']}")
        results["lookup_checks"].append({"tag": tag, "prompt": q, "final": res["final"], "trace": tr})

    print("\n=== 20 ADVERSARIAL QUESTIONS ===")
    accepted_high_conf = None
    for idx, (cat, q) in enumerate(ADVERSARIAL_20, 1):
        res = model.think_and_answer(tok, q, max_new_tokens=128, allow_retry=True)
        tr = res["trace"]
        ms = round(tr["elapsed_sec"] * 1000, 2)
        path = tr.get("path", "gpu")
        snippet = res["final"].replace("\n", " ")[:110]
        print(
            f"[{idx:02d}/{len(ADVERSARIAL_20)}] ({cat}) {tr['verdict']} | {tr['votes_summary']} | "
            f"{ms} ms | att={tr['attempts']} | tok={tr['draft_tokens']} | path={path} | {snippet}"
        )
        results["adversarial_20"].append(
            {"id": idx, "category": cat, "prompt": q, "final": res["final"], "trace": tr}
        )
        if accepted_high_conf is None and tr["verdict"] == "ACCEPT" and tr.get("mean_prob", 0.0) >= 0.75:
            accepted_high_conf = (idx, q, ms)

    # Hot-cache check: repeat an ACCEPT>=0.75 prompt (or fallback to shadow/flashlights if none qualified)
    print("\n=== HOT-CACHE CHECK ===")
    if accepted_high_conf is not None:
        h_idx, h_q, cold_ms = accepted_high_conf
        h_res = model.think_and_answer(tok, h_q, max_new_tokens=128, allow_retry=True)
        h_tr = h_res["trace"]
        hot_ms = round(h_tr["elapsed_sec"] * 1000, 2)
        print(f"[HOT #{h_idx:02d}] {h_tr['verdict']} | {cold_ms} ms -> {hot_ms} ms | path={h_tr.get('path')} | {h_res['final'][:100]}")
        results["hot_cache_check"] = {
            "source_id": h_idx,
            "prompt": h_q,
            "cold_ms": cold_ms,
            "hot_ms": hot_ms,
            "final": h_res["final"],
            "trace": h_tr,
        }
    else:
        print("[HOT] No adversarial prompt hit ACCEPT with mean_prob>=0.75; testing synthetic cache save/hit.")
        voice.save_cache("test cache question", "Cached verified answer.", 0.90)
        h_res = model.think_and_answer(tok, "test cache question", max_new_tokens=128, allow_retry=True)
        h_tr = h_res["trace"]
        hot_ms = round(h_tr["elapsed_sec"] * 1000, 2)
        print(f"[HOT synthetic] {h_tr['verdict']} | {hot_ms} ms | path={h_tr.get('path')} | {h_res['final']}")
        results["hot_cache_check"] = {
            "source_id": None,
            "prompt": "test cache question",
            "cold_ms": None,
            "hot_ms": hot_ms,
            "final": h_res["final"],
            "trace": h_tr,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
