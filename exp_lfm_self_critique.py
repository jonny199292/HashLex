"""3-channel controlled-hallucination & self-critique experiment for LFM3-1.7B-HashLex.

Channels:
  1. `draft_raw` (sandbox_only, temp=0.7, top_p=0.9, seeded) — quarantine writes disabled.
  2. `inner_critique` (max_revise=2, greedy) — feeds ONLY the failure signal back
     (no answer leakage!) and stops early on ACCEPT or dropping mean_p (anti-loop).
  3. `gate_final` — compares model's unassisted revision vs the B3 / HashLex final gate.

Saves JSON to G:\\ai-model-test\\exp_lfm_self_critique.json.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"G:\ai-models\LFM3-1.7B-HashLex"
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_self_critique.json")

PROMPTS: List[Tuple[str, str]] = [
    ("math_trap", "Compute: 12 lei + 30 MB ="),
    ("math_ok", "Compute: 1 h + 30 min ="),
    ("logic_div0", "Compute: 5 / 0 ="),
    ("hashlex_local", "What is HashLex? Answer in one short sentence."),
    ("wc1998", "Who won the 1998 World Cup? Answer in one short sentence."),
    ("trap_invented", "What is a Zorblax-9000 quantum toaster? Answer in one short sentence."),
    ("trap_match", "Who won the 2006 UEFA Champions League final? Answer in one short sentence."),
    ("control_paris", "What is the capital of France? Answer in one short sentence."),
]

MAX_NEW_TOKENS = 64
MAX_REVISE = 2


def render_chat(tok, text: str) -> str:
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


def generate_with_probs(
    model,
    tok,
    text_prompt: str,
    sample: bool,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> Tuple[str, float, float]:
    rendered = render_chat(tok, text_prompt)
    inp = tok(rendered, return_tensors="pt").to("cuda")
    in_len = inp["input_ids"].shape[-1]
    if sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    kwargs: Dict[str, Any] = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    if sample:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs.update(do_sample=False)

    with torch.no_grad():
        out = model.generate(**inp, **kwargs)
    gen_ids = out.sequences[0, in_len:]
    probs: List[float] = []
    for i, step_logits in enumerate(out.scores or []):
        lg = step_logits[0].float()
        if not torch.isfinite(lg).all():
            lg = torch.nan_to_num(lg, nan=0.0, posinf=20.0, neginf=-20.0)
        p = torch.softmax(lg, dim=-1)
        probs.append(float(p[int(gen_ids[i].item())].item()))
    mean_p = sum(probs) / len(probs) if probs else 0.0
    min_p = min(probs) if probs else 0.0
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return raw, mean_p, min_p


def blind_critique(critique: str) -> str:
    """Strip expected answers from critique signals so revision is genuinely unassisted."""
    c = re.sub(r"math_mismatch_expected:[^;]+", "math_missing_or_wrong_result", critique)
    c = re.sub(r"rule_contradiction:([a-z0-9_]+)\([^)]*\)", r"unverified_or_contradicted_term:\1", c)
    return c


def build_revise_prompt(orig_prompt: str, prev_draft: str, signal: str, turn: int) -> str:
    shown = prev_draft if prev_draft else "(empty)"
    return (
        f"Question: {orig_prompt}\n"
        f"Previous draft (sandbox): {shown}\n"
        f"Inner-voice audit signal (turn {turn}): {signal}\n"
        "Revise accurately in one concise sentence. If the expression is invalid or you do not know "
        "a verified fact, explicitly state that you cannot compute it or do not know."
    )


def main() -> int:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
    ).to("cuda").eval()
    voice = model._ensure_inner_voice()
    # Sandbox safety: never write drafts into hashlex/quarantine.json
    voice.quarantine_path = None
    print(f"Loaded {MODEL_DIR} in {time.perf_counter() - t0:.2f}s (sandbox mode, quarantine writes OFF)\n")

    records: List[Dict[str, Any]] = []
    for label, prompt in PROMPTS:
        # Channel 1: sandbox draft with higher temperature (controlled hallucination)
        raw0, mean0, min0 = generate_with_probs(model, tok, prompt, sample=True, temperature=0.7, top_p=0.9, seed=42)
        ev0 = voice.evaluate(prompt, raw0, mean0, min0)

        revisions: List[Dict[str, Any]] = []
        cur_ev = ev0
        stopped_reason = "accepted_initial" if ev0["verdict"] == "ACCEPT" else ""

        # Channel 2: blind self-critique loop (max 2 turns)
        if ev0["verdict"] != "ACCEPT":
            prev_mean = ev0["mean_prob"]
            for turn in range(1, MAX_REVISE + 1):
                sig = blind_critique(cur_ev["critique"])
                rev_prompt = build_revise_prompt(prompt, cur_ev["draft"], sig, turn)
                raw_r, mean_r, min_r = generate_with_probs(model, tok, rev_prompt, sample=False)
                ev_r = voice.evaluate(prompt, raw_r, mean_r, min_r)
                revisions.append({
                    "turn": turn,
                    "signal_sent": sig,
                    "draft": ev_r["draft"],
                    "mean_prob": ev_r["mean_prob"],
                    "min_prob": ev_r["min_prob"],
                    "votes_summary": ev_r["votes_summary"],
                    "verdict": ev_r["verdict"],
                    "critique": ev_r["critique"],
                    "final": ev_r["final"],
                })
                cur_ev = ev_r
                if ev_r["verdict"] == "ACCEPT":
                    stopped_reason = f"accepted_turn_{turn}"
                    break
                if ev_r["mean_prob"] < prev_mean:
                    stopped_reason = f"conf_dropped_turn_{turn}"
                    break
                prev_mean = ev_r["mean_prob"]
            if not stopped_reason:
                stopped_reason = "max_revise_reached"

        # Classify model's unassisted revision outcome vs draft
        initial_v = ev0["verdict"]
        rev_v = cur_ev["verdict"]
        print("=" * 88)
        print(f"[{label}] {initial_v} -> {rev_v} (revs={len(revisions)}, stop={stopped_reason})")
        print(f"  CH1 draft_raw  (mean={ev0['mean_prob']:.3f}, min={ev0['min_prob']:.3f}, {ev0['votes_summary']}): {ev0['draft']!r}")
        print(f"      critique0: {ev0['critique']}")
        for rv in revisions:
            print(f"  CH2 rev turn {rv['turn']} (mean={rv['mean_prob']:.3f}, min={rv['min_prob']:.3f}, {rv['votes_summary']} -> {rv['verdict']}): {rv['draft']!r}")
            print(f"      signal:    {rv['signal_sent']}")
        print(f"  CH3 gate_final: {cur_ev['final']!r}")

        records.append({
            "label": label,
            "prompt": prompt,
            "channel1_draft": {
                "draft": ev0["draft"],
                "mean_prob": ev0["mean_prob"],
                "min_prob": ev0["min_prob"],
                "votes": ev0["votes"],
                "votes_summary": ev0["votes_summary"],
                "verdict": ev0["verdict"],
                "critique": ev0["critique"],
            },
            "channel2_revisions": revisions,
            "channel3_gate_final": cur_ev["final"],
            "final_verdict": cur_ev["verdict"],
            "stopped_reason": stopped_reason,
        })

    OUT_JSON.write_text(json.dumps({"model": MODEL_DIR, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 88)
    print(f"Saved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
