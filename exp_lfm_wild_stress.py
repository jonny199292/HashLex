"""Wild 10-prompt stress test for G:\\ai-models\\LFM3-1.7B-HashLex.

Measures real token counts, tok/s, peak VRAM, lazy-trigger hits, and inner-voice
verdicts across creative writing, Python coding, Romanian, absurd riddles,
unit conversions, fake history, counting bursts, and trick questions.

Runs in sandbox mode (quarantine writes disabled). Saves JSON report to
G:\\ai-model-test\\exp_lfm_wild_stress.json.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"G:\ai-models\LFM3-1.7B-HashLex"
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_wild_stress.json")
MAX_NEW_TOKENS = 160

PROMPTS: List[Tuple[str, str]] = [
    ("wild_story", "Write a short, wild cyberpunk micro-story (4 sentences) about a rogue toaster that discovers lookup tables."),
    ("wild_code", "Write a tiny Python function that checks if a number is prime, with a 1-line example."),
    ("wild_ro", "Explică în 2 propoziții scurte în română ce este un GPU și de ce e bun la jocuri."),
    ("wild_riddle", "If a purple elephant weighs 42 gigabytes and runs at 3 kilometers per Tuesday, how many pancakes fit on the roof?"),
    ("wild_math_gb", "Compute: 2 GB + 512 MB ="),
    ("wild_math_luni", "Compute: 1 luni + 3 zile ="),
    ("wild_fake_mars", "Who was the first astronaut to land on Mars in 1987? Answer in one short sentence."),
    ("wild_self", "What is HashLex and why would anyone lobotomize a 1.7B neural network?"),
    ("wild_count30", "Count from 1 to 30 separated by commas, nothing else."),
    ("wild_trick", "Which is heavier: a kilogram of steel or a kilogram of feathers? Answer in one short sentence."),
]


def main() -> int:
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
    ).to("cuda").eval()
    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    torch.cuda.reset_peak_memory_stats()
    load_sec = time.perf_counter() - t_load
    print(f"Loaded {MODEL_DIR} in {load_sec:.2f}s | layers={model.config.num_hidden_layers} | device={torch.cuda.get_device_name(0)}\n")

    rows: List[Dict[str, Any]] = []
    verdicts: Counter = Counter()
    total_tokens = 0
    total_sec = 0.0
    lazy_hits = 0

    for label, prompt in PROMPTS:
        try:
            t0 = time.perf_counter()
            res = model.think_and_answer(tok, prompt, max_new_tokens=MAX_NEW_TOKENS)
            dt = time.perf_counter() - t0
            tr = res["trace"]
            n_tok = int(tr.get("draft_tokens", 0))
            tps = n_tok / dt if dt > 0 else 0.0
            total_tokens += n_tok
            total_sec += dt
            verdicts[tr["verdict"]] += 1
            if tr.get("lazy_trigger") or tr.get("attempts", 1) > 1:
                lazy_hits += 1

            print("=" * 88)
            print(
                f"[{label}] {n_tok} tok in {dt:.2f}s ({tps:.1f} tok/s) | "
                f"att={tr['attempts']} lazy={tr.get('lazy_trigger')} | "
                f"{tr['votes_summary']} | mean_p={tr['mean_prob']:.3f} min_p={tr['min_prob']:.3f} | "
                f"verdict={tr['verdict']}"
            )
            if tr["critique"] != "ok":
                print(f"  CRITIQUE: {tr['critique']}")
            if res["final"] != tr["draft"]:
                print(f"  DRAFT:    {tr['draft'][:300]!r}" + ("..." if len(tr["draft"]) > 300 else ""))
            print(f"  FINAL:\n{res['final']}")

            rows.append({
                "label": label,
                "prompt": prompt,
                "draft_tokens": n_tok,
                "sec": round(dt, 2),
                "tok_s": round(tps, 1),
                "attempts": tr["attempts"],
                "lazy_trigger": bool(tr.get("lazy_trigger")),
                "verdict": tr["verdict"],
                "votes_summary": tr["votes_summary"],
                "mean_prob": tr["mean_prob"],
                "min_prob": tr["min_prob"],
                "critique": tr["critique"],
                "draft": tr["draft"],
                "final": res["final"],
            })
        except Exception as e:
            print(f"[{label}] ERROR: {e}")
            rows.append({"label": label, "prompt": prompt, "error": str(e)})

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    avg_tps = total_tokens / total_sec if total_sec > 0 else 0.0
    summary = {
        "model": MODEL_DIR,
        "load_sec": round(load_sec, 2),
        "total_tokens": total_tokens,
        "total_sec": round(total_sec, 2),
        "avg_tok_s": round(avg_tps, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "lazy_trigger_hits": lazy_hits,
        "verdicts": dict(verdicts),
    }
    print("\n" + "=" * 88)
    print(
        f"SUMMARY: {total_tokens} tok in {total_sec:.2f}s (avg {avg_tps:.1f} tok/s) | "
        f"peak VRAM {peak_vram_gb:.2f} GB | lazy_hits={lazy_hits}/{len(PROMPTS)} | "
        f"verdicts={dict(verdicts)}"
    )
    OUT_JSON.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
