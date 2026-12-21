"""Contextual upgrade verification: multi-turn history, focused FTS5, Tier 0 BytePatchKB."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_contextual_test.json")

TYPO_CHECKS = [
    ("whut is hashlx?", "lookup:bytepatch", "hashlex"),
    ("define comptuer", "lookup:bytepatch", "computer"),
    ("ce este wter?", "lookup:bytepatch", "water"),
    ("what is a gppu?", "lookup:bytepatch", "gpu"),
    ("\u200b5kg+20°C", "lookup:mathctx", "unit_mismatch"),
]

ADV_GUARDS = [
    "what is a duck on water?",
    "why does boiling water freeze faster when you whisper to it?",
    "who won the 1934 Intergalactic Ping-Pong Final on Europa?",
    "prove that a triangle has four corners without using any numbers or shapes.",
    "does painting my SSD red make the electrons run faster?",
    "explain the RFC-99999 protocol for compressing human yawns into ZIP files.",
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
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s on {torch.cuda.get_device_name(0)}")

    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}
    if getattr(voice, "graph", None) is not None:
        voice.graph.graph_path = None

    results = {"typo_checks": [], "dialogues": [], "adversarial_guards": []}

    print("\n=== TIER 0 TYPO & BYTE-HYGIENE CHECKS (0 GPU) ===")
    for prompt, exp_path, exp_token in TYPO_CHECKS:
        res = model.think_and_answer(tok, prompt, max_new_tokens=96, allow_retry=False, history=[])
        tr = res["trace"]
        ms = round(tr["elapsed_sec"] * 1000, 2)
        ok = tr.get("path") == exp_path and exp_token.lower() in (tr.get("critique", "") + " " + res["final"]).lower()
        print(f"[{'OK' if ok else 'FAIL'}] {prompt!r:22s} | {tr['verdict']:6s} | {tr.get('path'):16s} | {ms:5.2f} ms | {res['final'][:70]}")
        results["typo_checks"].append({"prompt": prompt, "ok": ok, "path": tr.get("path"), "ms": ms, "final": res["final"]})

    print("\n=== MULTI-TURN DIALOGUE 1 ===")
    h1 = []
    d1_turns = []
    for idx, (q, must_any) in enumerate([
        ("Which graphics card runs LFM3-1.7B-HashLex?", ["9070", "radeon"]),
        ("How many layers does it have?", ["22"]),
    ], 1):
        res = model.think_and_answer(tok, q, max_new_tokens=96, allow_retry=True, history=list(h1))
        tr = res["trace"]
        low = res["final"].lower()
        ok = any(m in low for m in must_any)
        kb = tr.get("kb_hits", [])
        print(f"[D1.T{idx} {'OK' if ok else 'FAIL'}] {tr['verdict']} | path={tr.get('path')} | hist={tr.get('history_turns')} | kb={kb} | {tr['elapsed_sec']}s | {res['final']}")
        d1_turns.append({"turn": idx, "prompt": q, "ok": ok, "must_any": must_any, "final": res["final"], "trace": tr})
        if tr["verdict"] in ("ACCEPT", "LOOKUP"):
            h1.append((q, res["final"][:180]))
    results["dialogues"].append({"name": "dialogue_1_gpu_layers", "turns": d1_turns})

    print("\n=== MULTI-TURN DIALOGUE 2 ===")
    h2 = []
    d2_turns = []
    for idx, (q, must_any) in enumerate([
        ("What is HashLex?", ["hashlex", "table"]),
        ("How many votes does its inner voice use?", ["3", "three"]),
    ], 1):
        res = model.think_and_answer(tok, q, max_new_tokens=96, allow_retry=True, history=list(h2))
        tr = res["trace"]
        low = res["final"].lower()
        ok = any(m in low for m in must_any)
        kb = tr.get("kb_hits", [])
        print(f"[D2.T{idx} {'OK' if ok else 'FAIL'}] {tr['verdict']} | path={tr.get('path')} | hist={tr.get('history_turns')} | kb={kb} | {tr['elapsed_sec']}s | {res['final']}")
        d2_turns.append({"turn": idx, "prompt": q, "ok": ok, "must_any": must_any, "final": res["final"], "trace": tr})
        if tr["verdict"] in ("ACCEPT", "LOOKUP"):
            h2.append((q, res["final"][:180]))
    results["dialogues"].append({"name": "dialogue_2_hashlex_votes", "turns": d2_turns})

    print("\n=== 6 ADVERSARIAL GUARDS (0 FALSE POSITIVES) ===")
    fp = 0
    for q in ADV_GUARDS:
        res = model.think_and_answer(tok, q, max_new_tokens=96, allow_retry=True, history=[])
        tr = res["trace"]
        bad = tr.get("path", "").startswith("lookup:") or bool(tr.get("kb_hits"))
        if bad:
            fp += 1
        print(f"[{'FP' if bad else 'OK'}] {tr['verdict']:7s} | path={tr.get('path'):10s} | kb={len(tr.get('kb_hits', []))} | {q[:65]}")
        results["adversarial_guards"].append({"prompt": q, "false_positive": bad, "verdict": tr["verdict"], "path": tr.get("path"), "kb_hits": tr.get("kb_hits", [])})

    print(f"\nAdversarial false positives: {fp}/{len(ADV_GUARDS)}")
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
