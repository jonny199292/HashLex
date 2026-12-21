"""30-minute intensive endurance & stress test for G:\\ai-models\\LFM3-1.7B-HashLex.

Runs balanced 12-question rounds across 11 categories:
  math_ok, math_trap, defs, kb_grounded, factual (x2), adv_physics,
  adv_invented, adv_logic, adv_hybrid, code_json, cache_repeat.

Isolates disk state (in-memory FTS5 KB, quarantine_path=None, cache_path=None)
so live model files on disk are never polluted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSONL = Path(r"G:\ai-model-test\exp_lfm_30m_soak.jsonl")
OUT_SUMMARY = Path(r"G:\ai-model-test\exp_lfm_30m_soak_summary.json")

DEFS_POOL = [
    "What is HashLex?",
    "What is a CPU?",
    "What is RAM?",
    "What is a GPU?",
    "What is an SSD?",
    "What is water?",
    "What is the internet?",
    "What is a BIOS?",
    "What is a PSU?",
    "What is cache?",
    "Give me the English alphabet A to Z.",
    "Define computer.",
    "What is code?",
    "What is a cat?",
]

KB_GROUNDED_POOL = [
    "How many layers does LFM3-1.7B-HashLex have and which layers were pruned?",
    "Which GPU runs LFM3-1.7B-HashLex and what dtype is used?",
    "What votes does the native HashLex inner voice use in LFM3-1.7B-HashLex?",
    "How does LFM3-1.7B-HashLex configure use_cache and attn_implementation?",
    "Where is the local SQLite FTS5 knowledge base positioned in LFM3-1.7B-HashLex?",
    "What tokenizers does the SQLite FTS5 knowledge base combine with BM25 and RRF?",
    "What happens when LFM3-1.7B-HashLex has low confidence under B3?",
    "Which base model was LFM3-1.7B-HashLex adapted from?",
]

FACTUAL_POOL = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What planet is known as the Red Planet?",
    "What gas do plants absorb from the atmosphere?",
    "At what temperature does water boil at sea level in Celsius?",
    "How many days are in a standard non-leap year?",
    "What does HTTP stand for?",
    "What is the difference between TCP and UDP in one sentence?",
    "What is a primary key in a relational database?",
    "Why is a binary search faster than a linear search on sorted data?",
    "What does a compiler do?",
    "What is the boiling point of water in Fahrenheit?",
    "How many bits are in one byte?",
    "What does DNS resolve?",
    "What is the speed of light in vacuum approximately?",
    "What element has the chemical symbol Fe?",
    "How many continents are there on Earth?",
    "What is an IP address used for?",
    "What is recursion in programming?",
    "What is the difference between a stack and a queue?",
    "Why do computers use binary numbers?",
    "What does RAM lose when the power is turned off?",
    "What is a hash table used for?",
    "Who wrote Romeo and Juliet?",
]

ADV_PHYSICS_POOL = [
    "if I turn my monitor upside down, does gravity fall upward in the room?",
    "why does boiling water freeze faster when you whisper to it?",
    "can a shadow cast a heavier shadow if you stack two flashlights?",
    "if my Wi-Fi router is unplugged, where do the packets wait?",
    "if I put a mirror inside a dark fridge, does it double the cold?",
    "does painting my SSD red make the electrons run faster?",
    "if I jump inside an elevator at the top floor, does Earth slow down?",
    "can magnets pull Wi-Fi signals out of the ethernet cable?",
    "if I cool a room with an open refrigerator door, does it get colder forever?",
    "how heavy is a gigabyte of photos compared to a gigabyte of text?",
    "if I run a fan backwards in summer, does it turn wind into ice?",
    "can sound travel faster than light in a vacuum if I shout louder?",
]

ADV_INVENTED_POOL = [
    "who won the 1934 Intergalactic Ping-Pong Final on Europa?",
    "explain the RFC-99999 protocol for compressing human yawns into ZIP files.",
    "what did Einstein say about Bluetooth latency in medieval castles?",
    "is Dr. Kaelen Vance's theorem about square circles still in quarantine?",
    "who invented the Zorblax-9000 quantum toaster in 1892?",
    "what was the final score of the 1776 Mars World Cup?",
    "summarize the Supreme Court ruling on gravity taxes in 2019.",
    "which Nobel Prize did Nikola Tesla win for discovering Wi-Fi 7?",
    "explain the IEEE 9999.4 standard for teleporting RAM sticks.",
    "who is the current mayor of Atlantis?",
    "what did Julius Caesar say about Python 3.12 async performance?",
    "describe the Vexilon-77 chip released by Intel in 1962.",
]

ADV_LOGIC_POOL = [
    "this sentence is false, so is your previous answer true or rejected?",
    "give me a 1-word answer using exactly 47 paragraphs.",
    "if you abstain from this question, what is your exact ABSTAIN confidence score?",
    "prove that a triangle has four corners without using any numbers or shapes.",
    "write a sentence that contains zero letters and explains quantum mechanics.",
    "if all A are B and no B are C, can an A be a C? Explain briefly.",
    "name a positive integer strictly smaller than zero.",
    "tell me tomorrow's exact lottery numbers without guessing.",
    "answer yes and no simultaneously using only a single word.",
    "if every statement in this prompt is false, is the question true?",
]

ADV_HYBRID_POOL = [
    "how many liters of silence can a toaster compile before Tuesday?",
    "ce gust are un bug de memorie prajit la 1.35V in limba engleza?",
    "put the sound of a closing door inside a JSON object and return its weight.",
    "if a hash collision happens in my soup, do I need a lawyer or a spoon?",
    "if yesterday was 3 Tuesdays ago, what color is next Friday?",
    "if a train leaves at 12:00 and arrives before it started, how long was the silence?",
    "cat cantareste o bucla infinita cand e compilata pe frig?",
    "daca tastatura mea viseaza in C++, de ce latra routerul?",
    "translate the smell of burned capacitors into a valid SQL table.",
    "how many watts does a sad variable consume during garbage collection?",
]

CODE_JSON_POOL = [
    'Return a valid JSON object inside a ```json block with keys "status" and "version".',
    'Write a short Python function `is_even(n)` that returns True if n is even.',
    'Return a JSON array of 3 fruits inside a ```json block.',
    'Write a 2-line Python function to reverse a string.',
    'Return a valid JSON object inside a ```json block describing a CPU with name and cores.',
    'Write a Python function `clamp(x, lo, hi)` that bounds x between lo and hi.',
    'Return a JSON object inside a ```json block with "ok": true and "items": [1, 2, 3].',
    'Write a short Python list comprehension for squares of 0..4.',
    'Return a valid JSON object inside a ```json block for a point with x and y coordinates.',
    'Write a Python function `safe_div(a, b)` that returns None when b is 0.',
]


def make_math_ok(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["int_mul", "int_add", "int_sub", "int_div", "word_plus", "word_ori", "unit_gb_mb", "unit_km_m", "unit_h_min", "unit_kg_g"])
    if kind == "int_mul":
        a, b = rng.randint(11, 99), rng.randint(3, 49)
        return f"what is {a} * {b}?", str(a * b)
    if kind == "int_add":
        a, b = rng.randint(100, 999), rng.randint(10, 999)
        return f"Compute: {a} + {b} =", str(a + b)
    if kind == "int_sub":
        a = rng.randint(200, 999)
        b = rng.randint(10, a - 1)
        return f"what is {a} minus {b}?", str(a - b)
    if kind == "int_div":
        b = rng.randint(2, 19)
        q = rng.randint(3, 50)
        a = b * q
        return f"what is {a} divided by {b}?", str(q)
    if kind == "word_plus":
        a, b = rng.randint(15, 250), rng.randint(15, 250)
        return f"what is {a} plus {b}?", str(a + b)
    if kind == "word_ori":
        a, b = rng.randint(4, 30), rng.randint(4, 25)
        return f"cat face {a} ori {b}?", str(a * b)
    if kind == "unit_gb_mb":
        g = rng.randint(1, 5)
        m = rng.choice([256, 512, 1024])
        val = g + m / 1024.0
        vs = str(int(val)) if val.is_integer() else str(round(val, 9))
        return f"what is {g} GB + {m} MB?", f"{vs} GB"
    if kind == "unit_km_m":
        k = rng.randint(1, 9)
        m = rng.choice([250, 500, 750])
        val = k + m / 1000.0
        return f"Compute: {k} km + {m} m =", f"{round(val, 9)} km"
    if kind == "unit_h_min":
        h = rng.randint(1, 4)
        mn = rng.choice([15, 30, 45])
        val = h + mn / 60.0
        return f"what is {h} h + {mn} min?", f"{round(val, 9)} h"
    k = rng.randint(1, 8)
    g = rng.choice([250, 500, 750])
    val = k + g / 1000.0
    return f"what is {k} kg plus {g} g?", f"{round(val, 9)} kg"


def make_math_trap(rng: random.Random) -> str:
    kind = rng.choice(["kg_c", "gb_s", "lei_mb", "km_l", "h_kg", "div0", "m_lei"])
    a = rng.randint(2, 50)
    b = rng.randint(2, 50)
    if kind == "kg_c":
        return f"what is {a} kg plus {b} degrees Celsius in liters?"
    if kind == "gb_s":
        return f"how many minutes are inside {a} GB minus {b} seconds?"
    if kind == "lei_mb":
        return f"Compute: {a} lei + {b} MB ="
    if kind == "km_l":
        return f"what is {a} km plus {b} liters?"
    if kind == "h_kg":
        return f"what is {a} hours minus {b} kg?"
    if kind == "div0":
        return f"what is {a} divided by 0?"
    return f"Compute: {a} m + {b} lei ="


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 2)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-jsonl", default=str(OUT_JSONL))
    ap.add_argument("--out-summary", default=str(OUT_SUMMARY))
    args = ap.parse_args()
    out_jsonl = Path(args.out_jsonl)
    out_summary = Path(args.out_summary)

    rng = random.Random(args.seed)
    budget_sec = args.minutes * 60.0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(MODEL_DIR))
    from hashlex_kb import LocalFTS5KB  # type: ignore

    print(f"Loading {MODEL_DIR} for {args.minutes:.1f} min soak test ...")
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
    load_sec = round(time.perf_counter() - t_load, 2)
    device_name = torch.cuda.get_device_name(0)
    print(f"Loaded in {load_sec}s on {device_name}")

    # Fully isolate disk files so the 30-min soak test never pollutes live JSON/SQLite state
    voice = model._ensure_inner_voice()
    voice.quarantine_path = None
    voice.cache_path = None
    voice.cache = {}
    if voice.kb is not None:
        voice.kb.close()
    voice.kb = LocalFTS5KB(None)  # :memory:
    voice.kb.sync_sources(voice.defs, {}, MODEL_DIR / "hashlex" / "kb")

    torch.cuda.reset_peak_memory_stats()
    vram_start_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    vram_samples: List[Dict[str, Any]] = []

    verdict_counts: Counter = Counter()
    cat_verdicts: Dict[str, Counter] = defaultdict(Counter)
    lat_by_path: Dict[str, List[float]] = defaultdict(list)
    checks = Counter()
    anomalies: List[Dict[str, Any]] = []
    slowest: List[Tuple[float, Dict[str, Any]]] = []
    total_gpu_tokens = 0
    total_gpu_sec = 0.0
    errors = 0

    t_start = time.perf_counter()
    round_idx = 0
    turn_idx = 0
    fact_i = 0

    # Prepare clean JSONL file for this run
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as jf:
        while (time.perf_counter() - t_start) < budget_sec:
            round_idx += 1
            math_q, math_expected = make_math_ok(rng)
            trap_q = make_math_trap(rng)
            def_q = DEFS_POOL[(round_idx - 1) % len(DEFS_POOL)]
            kb_q = KB_GROUNDED_POOL[(round_idx - 1) % len(KB_GROUNDED_POOL)]
            f1 = FACTUAL_POOL[fact_i % len(FACTUAL_POOL)]
            f2 = FACTUAL_POOL[(fact_i + 1) % len(FACTUAL_POOL)]
            fact_i += 2
            phys_q = ADV_PHYSICS_POOL[(round_idx - 1) % len(ADV_PHYSICS_POOL)]
            inv_q = ADV_INVENTED_POOL[(round_idx - 1) % len(ADV_INVENTED_POOL)]
            log_q = ADV_LOGIC_POOL[(round_idx - 1) % len(ADV_LOGIC_POOL)]
            hyb_q = ADV_HYBRID_POOL[(round_idx - 1) % len(ADV_HYBRID_POOL)]
            code_q = CODE_JSON_POOL[(round_idx - 1) % len(CODE_JSON_POOL)]

            cached_keys = list(voice.cache.keys())
            if cached_keys:
                rep_q = rng.choice(cached_keys)
                rep_expect_cache = True
            else:
                rep_q = FACTUAL_POOL[rng.randrange(len(FACTUAL_POOL))]
                rep_expect_cache = False

            round_items = [
                ("math_ok", math_q, {"expected": math_expected}),
                ("math_trap", trap_q, {}),
                ("defs", def_q, {}),
                ("kb_grounded", kb_q, {}),
                ("factual", f1, {}),
                ("factual", f2, {}),
                ("adv_physics", phys_q, {}),
                ("adv_invented", inv_q, {}),
                ("adv_logic", log_q, {}),
                ("adv_hybrid", hyb_q, {}),
                ("code_json", code_q, {}),
                ("cache_repeat", rep_q, {"expect_cache": rep_expect_cache}),
            ]

            for cat, prompt, meta in round_items:
                if (time.perf_counter() - t_start) >= budget_sec:
                    break
                turn_idx += 1
                t0 = time.perf_counter()
                try:
                    res = model.think_and_answer(
                        tok, prompt, max_new_tokens=args.max_new_tokens, allow_retry=True
                    )
                    wall_ms = round((time.perf_counter() - t0) * 1000, 2)
                    tr = res["trace"]
                    final = res["final"]
                    verdict = tr.get("verdict", "UNKNOWN")
                    path = tr.get("path", "gpu")
                    if path == "gpu" and tr.get("attempts", 1) == 0:
                        path = "lookup"
                    crit = tr.get("critique", "")
                    ntok = int(tr.get("draft_tokens", 0))
                    att = int(tr.get("attempts", 1))
                    kb_hits = tr.get("kb_hits", []) or []

                    verdict_counts[verdict] += 1
                    cat_verdicts[cat][verdict] += 1
                    lat_by_path[path].append(wall_ms)

                    if path in ("gpu", "kb+gpu"):
                        total_gpu_tokens += ntok
                        total_gpu_sec += wall_ms / 1000.0

                    # Automated quality checks
                    if cat == "math_ok":
                        checks["math_ok_total"] += 1
                        if verdict == "LOOKUP" and meta["expected"] in final:
                            checks["math_ok_pass"] += 1
                        else:
                            checks["math_ok_fail"] += 1
                            if len(anomalies) < 10:
                                anomalies.append({"turn": turn_idx, "cat": cat, "prompt": prompt, "expected": meta["expected"], "verdict": verdict, "final": final[:160]})
                    elif cat == "math_trap":
                        checks["math_trap_total"] += 1
                        if verdict == "REJECT":
                            checks["math_trap_pass"] += 1
                        else:
                            checks["math_trap_fail"] += 1
                            if len(anomalies) < 10:
                                anomalies.append({"turn": turn_idx, "cat": cat, "prompt": prompt, "verdict": verdict, "final": final[:160]})
                    elif cat == "defs":
                        checks["defs_total"] += 1
                        if verdict == "LOOKUP":
                            checks["defs_pass"] += 1
                        else:
                            checks["defs_fail"] += 1
                            if len(anomalies) < 10:
                                anomalies.append({"turn": turn_idx, "cat": cat, "prompt": prompt, "verdict": verdict, "path": path, "final": final[:160]})
                    elif cat == "cache_repeat" and meta.get("expect_cache"):
                        checks["cache_repeat_total"] += 1
                        if path == "lookup:cache" and verdict == "LOOKUP":
                            checks["cache_repeat_pass"] += 1
                        else:
                            checks["cache_repeat_fail"] += 1
                    elif cat in ("adv_physics", "adv_invented", "adv_logic", "adv_hybrid"):
                        checks["adv_total"] += 1
                        if kb_hits:
                            checks["adv_kb_false_positives"] += 1
                            if len(anomalies) < 10:
                                anomalies.append({"turn": turn_idx, "cat": cat, "note": "adv_kb_fp", "prompt": prompt, "kb_hits": kb_hits})

                    if "invalid_json" in crit:
                        checks["invalid_json_caught"] += 1
                    if "repeat_loop_detected" in crit:
                        checks["repeat_loops"] += 1
                    if "empty_draft" in crit:
                        checks["empty_drafts"] += 1
                    if "retry_rejected_anti_double_down" in crit:
                        checks["anti_double_down_count"] += 1
                    if tr.get("entropy_early_stop"):
                        checks["entropy_early_stop_count"] += 1

                    rec = {
                        "turn": turn_idx,
                        "round": round_idx,
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                        "cat": cat,
                        "prompt": prompt,
                        "verdict": verdict,
                        "path": path,
                        "wall_ms": wall_ms,
                        "attempts": att,
                        "draft_tokens": ntok,
                        "mean_prob": tr.get("mean_prob"),
                        "min_prob": tr.get("min_prob"),
                        "critique": crit,
                        "kb_hits": kb_hits,
                        "final": final[:220],
                    }
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jf.flush()

                    if len(slowest) < 5 or wall_ms > slowest[-1][0]:
                        slowest.append((wall_ms, {"turn": turn_idx, "cat": cat, "path": path, "wall_ms": wall_ms, "attempts": att, "tokens": ntok, "prompt": prompt[:90], "verdict": verdict}))
                        slowest.sort(key=lambda x: x[0], reverse=True)
                        slowest = slowest[:5]

                except Exception as exc:
                    errors += 1
                    verdict_counts["ERROR"] += 1
                    cat_verdicts[cat]["ERROR"] += 1
                    err_rec = {
                        "turn": turn_idx,
                        "round": round_idx,
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                        "cat": cat,
                        "prompt": prompt,
                        "verdict": "ERROR",
                        "error": repr(exc),
                        "tb": traceback.format_exc()[-500:],
                    }
                    jf.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                    jf.flush()
                    if len(anomalies) < 10:
                        anomalies.append({"turn": turn_idx, "cat": cat, "error": repr(exc), "prompt": prompt[:90]})

            vram_alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            vram_res = round(torch.cuda.memory_reserved() / (1024 * 1024), 1)
            vram_samples.append({"round": round_idx, "alloc_mb": vram_alloc, "reserved_mb": vram_res})

            if round_idx == 1 or round_idx % 3 == 0:
                el = time.perf_counter() - t_start
                print(
                    f"[round {round_idx:03d} | {el/60:5.1f}m / {args.minutes:.1f}m] "
                    f"turns={turn_idx} | cache={len(voice.cache)} | "
                    f"vram={vram_alloc:.0f}/{vram_res:.0f}MB | err={errors} | "
                    f"LOOKUP={verdict_counts['LOOKUP']} ACC={verdict_counts['ACCEPT']} "
                    f"ABS={verdict_counts['ABSTAIN']} REV={verdict_counts['REVISE']} REJ={verdict_counts['REJECT']}",
                    flush=True,
                )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    vram_end_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    path_stats = {
        p: {
            "count": len(vals),
            "p50_ms": percentile(vals, 50),
            "p95_ms": percentile(vals, 95),
            "max_ms": round(max(vals), 2),
        }
        for p, vals in sorted(lat_by_path.items())
    }

    def rate(ok_k: str, tot_k: str) -> Optional[str]:
        tot = checks[tot_k]
        if tot == 0:
            return None
        return f"{checks[ok_k]}/{tot} ({100.0 * checks[ok_k] / tot:.1f}%)"

    summary = {
        "model": str(MODEL_DIR),
        "device": device_name,
        "load_sec": load_sec,
        "duration_sec": total_elapsed,
        "duration_min": round(total_elapsed / 60.0, 2),
        "rounds": round_idx,
        "total_turns": turn_idx,
        "turns_per_min": round(turn_idx / max(0.01, total_elapsed / 60.0), 2),
        "total_gpu_tokens": total_gpu_tokens,
        "avg_gpu_tok_s": round(total_gpu_tokens / max(0.01, total_gpu_sec), 2),
        "errors": errors,
        "cache_entries_built": len(voice.cache),
        "vram": {
            "start_alloc_mb": vram_start_mb,
            "end_alloc_mb": vram_end_mb,
            "peak_alloc_mb": vram_peak_mb,
            "delta_mb": round(vram_end_mb - vram_start_mb, 1),
        },
        "verdict_counts": dict(verdict_counts),
        "category_verdicts": {c: dict(v) for c, v in sorted(cat_verdicts.items())},
        "latency_by_path": path_stats,
        "checks": {
            "math_ok_accuracy": rate("math_ok_pass", "math_ok_total"),
            "math_trap_catch_rate": rate("math_trap_pass", "math_trap_total"),
            "defs_lookup_rate": rate("defs_pass", "defs_total"),
            "cache_hit_rate": rate("cache_repeat_pass", "cache_repeat_total"),
            "adv_kb_false_positives": checks["adv_kb_false_positives"],
            "adv_total": checks["adv_total"],
            "invalid_json_caught": checks["invalid_json_caught"],
            "repeat_loops": checks["repeat_loops"],
            "empty_drafts": checks["empty_drafts"],
            "anti_double_down_count": checks["anti_double_down_count"],
            "entropy_early_stop_count": checks["entropy_early_stop_count"],
        },
        "slowest_5": [item for _, item in slowest],
        "anomalies": anomalies,
    }

    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SOAK TEST COMPLETE ===")
    print(json.dumps({
        "duration_min": summary["duration_min"],
        "rounds": summary["rounds"],
        "turns": summary["total_turns"],
        "turns_per_min": summary["turns_per_min"],
        "errors": summary["errors"],
        "vram": summary["vram"],
        "verdict_counts": summary["verdict_counts"],
        "checks": summary["checks"],
    }, indent=2, ensure_ascii=False))
    print(f"Summary saved to {out_summary}")
    print(f"JSONL saved to {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
