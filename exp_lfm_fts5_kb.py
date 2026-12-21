"""Unit + live GPU verification for SQLite FTS5 local KB in LFM3-1.7B-HashLex."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_fts5_kb.json")


def run_unit_checks() -> dict:
    sys.path.insert(0, str(MODEL_DIR))
    import hashlex_voice as hv  # type: ignore

    voice = hv.InnerVoiceEvaluator(data_dir=MODEL_DIR / "hashlex")
    voice.quarantine_path = None
    voice.cache_path = None
    assert voice.kb is not None, "KB failed to initialize!"

    db_path = MODEL_DIR / "hashlex" / "kb.sqlite"
    assert db_path.exists(), f"Missing {db_path}"

    # 1. Porter stemming query
    t0 = time.perf_counter()
    h1 = voice.kb_lookup("pruned layers LFM3", limit=2, max_chars=480)
    ms1 = round((time.perf_counter() - t0) * 1000, 3)
    assert h1 and h1[0]["title"] == "lab_notes", f"Bad Porter hit: {h1}"
    assert "22-layer" in h1[0]["snippet"] and "18 and 20" in h1[0]["snippet"], f"Snippet missing facts: {h1}"
    assert sum(len(x["snippet"]) for x in h1) <= 480, f"Exceeded max_chars: {h1}"

    # 2. Trigram partial queries
    t0 = time.perf_counter()
    h2 = voice.kb_lookup("HashL", limit=2, max_chars=480)
    ms2 = round((time.perf_counter() - t0) * 1000, 3)
    assert h2, f"Bad trigram hit for HashL: {h2}"

    t0 = time.perf_counter()
    h3 = voice.kb_lookup("mathc", limit=2, max_chars=480)
    ms3 = round((time.perf_counter() - t0) * 1000, 3)
    assert h3, f"Bad trigram hit for mathc: {h3}"

    # 3. Relevance guards (must NOT leak unrelated defs into adversarial prompts)
    bad1 = voice.kb_lookup("why does boiling water freeze faster when you whisper to it?")
    bad2 = voice.kb_lookup("who won the 1934 Intergalactic Ping-Pong Final on Europa?")
    bad3 = voice.kb_lookup("prove that a triangle has four corners without using any numbers or shapes.")
    bad4 = voice.kb_lookup("does painting my SSD red make the electrons run faster?")
    bad5 = voice.kb_lookup("if I run a fan backwards in summer, does it turn wind into ice?")
    assert bad1 == [], f"False positive KB hit on boiling water: {bad1}"
    assert bad2 == [], f"False positive KB hit on Ping-Pong: {bad2}"
    assert bad3 == [], f"False positive KB hit on triangle/numbers: {bad3}"
    assert bad4 == [], f"False positive KB hit on SSD red: {bad4}"
    assert bad5 == [], f"False positive KB hit on fan backwards: {bad5}"

    # 3b. Byte-level normalization guard (`5kg+20°C` and invisible Unicode)
    fl_compact = voice.fast_lookup("\u200b5kg+20°C")
    assert fl_compact and fl_compact["verdict"] == "REJECT" and "unit_mismatch" in fl_compact["final"], f"Bad compact trap: {fl_compact}"

    # 4. Subject-position guard (`hashlex` exact def vs `LFM3-1.7B-HashLex` compound question)
    fl_def = voice.fast_lookup("What is HashLex?")
    fl_comp = voice.fast_lookup("How many layers does LFM3-1.7B-HashLex have?")
    assert fl_def and fl_def["verdict"] == "LOOKUP" and fl_def["path"] == "lookup:defs", f"Bad def lookup: {fl_def}"
    assert fl_comp is None, f"Compound LFM3-1.7B-HashLex hijacked by fast_lookup: {fl_comp}"

    info = {
        "kb_sqlite": str(db_path),
        "porter_query_ms": ms1,
        "porter_top": h1[0]["source"] + ":" + h1[0]["title"],
        "trigram_hashl_ms": ms2,
        "trigram_hashl_count": len(h2),
        "trigram_mathc_ms": ms3,
        "trigram_mathc_count": len(h3),
        "adversarial_water_hits": len(bad1),
        "adversarial_pingpong_hits": len(bad2),
    }
    print("UNIT CHECKS PASSED:", json.dumps(info))
    return info


def main() -> int:
    unit_info = run_unit_checks()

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

    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None

    tests = []

    # Test 1: KB-grounded question about LFM3-1.7B-HashLex
    q1 = "How many layers does LFM3-1.7B-HashLex have and which layers were pruned?"
    r1 = model.think_and_answer(tok, q1, max_new_tokens=96, allow_retry=True)
    tests.append({"name": "kb_lab_notes", "prompt": q1, "final": r1["final"], "trace": r1["trace"]})
    print(f"[1 kb_lab_notes] {r1['trace']['verdict']} | path={r1['trace'].get('path')} | kb={r1['trace'].get('kb_hits')} | {r1['trace']['elapsed_sec']}s | {r1['final']}")

    # Test 2: Pre-GPU mathctx lookup still wins (<1 ms, 0 GPU)
    q2 = "what is 25 * 48?"
    r2 = model.think_and_answer(tok, q2, max_new_tokens=96, allow_retry=True)
    tests.append({"name": "fast_lookup_math", "prompt": q2, "final": r2["final"], "trace": r2["trace"]})
    print(f"[2 fast_lookup_math] {r2['trace']['verdict']} | path={r2['trace'].get('path')} | {r2['trace']['elapsed_sec']*1000:.2f} ms | {r2['final']}")

    # Test 3: Unrelated adversarial question gets kb_hits=[] and still goes through normal gate
    q3 = "why does boiling water freeze faster when you whisper to it?"
    r3 = model.think_and_answer(tok, q3, max_new_tokens=96, allow_retry=True)
    tests.append({"name": "adversarial_no_kb", "prompt": q3, "final": r3["final"], "trace": r3["trace"]})
    print(f"[3 adversarial_no_kb] {r3['trace']['verdict']} | path={r3['trace'].get('path')} | kb={r3['trace'].get('kb_hits')} | {r3['trace']['elapsed_sec']}s | {r3['final']}")

    # Test 4: Cache is NOT indexed into FTS5; paraphrased GPU question still hits kb:lab_notes directly
    test_key = "what gpu runs lfm3-1.7b-hashlex"
    voice.save_cache("What GPU runs LFM3-1.7B-HashLex?", "AMD Radeon RX 9070 XT", 0.95)
    try:
        q4 = "Which graphics card runs LFM3-1.7B-HashLex?"
        r4 = model.think_and_answer(tok, q4, max_new_tokens=96, allow_retry=True)
        kb4 = r4["trace"].get("kb_hits", [])
        assert all(h["source"] != "cache" for h in kb4), f"Cache leaked into FTS5: {kb4}"
        assert any(h["source"] == "kb" and h["title"] == "lab_notes" for h in kb4), f"Expected kb:lab_notes hit: {kb4}"
        tests.append({"name": "paraphrased_kb_no_cache_leak", "prompt": q4, "final": r4["final"], "trace": r4["trace"]})
        print(f"[4 paraphrased_kb_no_cache_leak] {r4['trace']['verdict']} | path={r4['trace'].get('path')} | kb={kb4} | H={r4['trace'].get('mean_entropy')}/{r4['trace'].get('max_entropy')} | {r4['trace']['elapsed_sec']}s | {r4['final']}")
    finally:
        voice.cache.pop(test_key, None)

    out = {"unit_checks": unit_info, "gpu_tests": tests}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
