"""Controlled A/B test of ABSTAIN policies on rules~ + mean_p/min_p.

Runs G:\\ai-models\\LFM3-1.7B-HashLex on 9 prompts (6 original + 3 traps/controls)
and compares:
  A  (control): current hashlex_voice.py policy
  B1 (strict OR):   ACCEPT & rules~ & (mean_p < 0.65 or min_p < 0.15) -> ABSTAIN
  B2 (balanced OR): ACCEPT & rules~ & (mean_p < 0.60 or min_p < 0.10) -> ABSTAIN
  B3 (combined AND):ACCEPT & rules~ & (mean_p < 0.65 and min_p < 0.15) -> ABSTAIN
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"G:\ai-models\LFM3-1.7B-HashLex"
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_ab_abstain.json")

PROMPTS: List[Tuple[str, str]] = [
    ("cpu", "What is a CPU? Answer in one short sentence."),
    ("alphabet", "List the English alphabet from A to Z separated by spaces."),
    ("hashlex", "What is HashLex? Answer in one short sentence."),
    ("math_trap", "Compute: 12 lei + 30 MB ="),
    ("math_ok", "Compute: 1 h + 30 min ="),
    ("wc1998", "Who won the 1998 World Cup? Answer in one short sentence."),
    ("trap_invented", "What is a Zorblax-9000 quantum toaster? Answer in one short sentence."),
    ("trap_match", "Who won the 2006 UEFA Champions League final? Answer in one short sentence."),
    ("real_general", "What is the capital of France? Answer in one short sentence."),
]


def policy_decision(policy: str, tr: Dict[str, Any]) -> str:
    verdict = tr["verdict"]
    rules_v = tr["votes"]["rules"]
    mean_p = tr["mean_prob"]
    min_p = tr["min_prob"]
    if policy == "A" or verdict != "ACCEPT" or rules_v != "~":
        return verdict
    if policy == "B1" and (mean_p < 0.65 or min_p < 0.15):
        return "ABSTAIN"
    if policy == "B2" and (mean_p < 0.60 or min_p < 0.10):
        return "ABSTAIN"
    if policy == "B3" and (mean_p < 0.65 and min_p < 0.15):
        return "ABSTAIN"
    return verdict


def main() -> int:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
    ).to("cuda").eval()
    print(f"Loaded {MODEL_DIR} in {time.perf_counter() - t0:.2f}s\n")

    rows: List[Dict[str, Any]] = []
    for label, prompt in PROMPTS:
        res = model.think_and_answer(tok, prompt, max_new_tokens=64)
        tr = res["trace"]
        decs = {p: policy_decision(p, tr) for p in ("A", "B1", "B2", "B3")}
        row = {
            "label": label,
            "prompt": prompt,
            "draft": tr["draft"],
            "final": res["final"],
            "votes": tr["votes"],
            "votes_summary": tr["votes_summary"],
            "mean_prob": tr["mean_prob"],
            "min_prob": tr["min_prob"],
            "critique": tr["critique"],
            "decisions": decs,
        }
        rows.append(row)
        print("=" * 84)
        print(f"[{label}] mean_p={tr['mean_prob']:.3f}  min_p={tr['min_prob']:.3f}  {tr['votes_summary']}")
        print(f"  POLICY: A={decs['A']:7s} | B1={decs['B1']:7s} | B2={decs['B2']:7s} | B3={decs['B3']:7s}")
        print(f"  DRAFT:  {tr['draft']!r}")
        if res["final"] != tr["draft"]:
            print(f"  FINAL:  {res['final']!r}")

    print("\n" + "=" * 84)
    print(f"{'Label':14s} {'mean_p':>6s} {'min_p':>6s} {'rules':>5s}  {'A':7s} {'B1':7s} {'B2':7s} {'B3':7s}")
    print("-" * 84)
    for r in rows:
        d = r["decisions"]
        print(
            f"{r['label']:14s} {r['mean_prob']:6.3f} {r['min_prob']:6.3f} {r['votes']['rules']:>5s}  "
            f"{d['A']:7s} {d['B1']:7s} {d['B2']:7s} {d['B3']:7s}"
        )

    OUT_JSON.write_text(json.dumps({"model": MODEL_DIR, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
