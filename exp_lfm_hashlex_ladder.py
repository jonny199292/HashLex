"""Progressive 7-step ladder pushing LiquidAI/LFM3-1.7B toward HashLex.

Loads LFM3-1.7B once on RX 9070 XT (ROCm, bf16, eager, use_cache=False) and
swaps non-destructive PyTorch forward hooks in RAM across steps 0..6:
  Step 0: Baseline LFM3-1.7B intact (no HashLex)
  Step 1: LFM3-1.7B intact + HashLex prosthesis (alpha=6.0, mathctx gate)
  Step 2: Light MLP lobotomy (layers 20..23 = 0)  [naked vs + HashLex]
  Step 3: Half MLP lobotomy  (layers 12..23 = 0)  [naked vs + HashLex]
  Step 4: Full MLP lobotomy  (layers  0..23 = 0)  [naked vs + HashLex]
  Step 5: Local-only hybrid  (full_attn 0 + MLP 12..23 = 0) [naked vs + HashLex]
  Step 6: Max HashLex takeover (all 24 MLP = 0 + all 6 full_attn = 0,
          alpha=18.0, soft attention penalty, mathctx, NO_RULE abstention)

Model files on disk are never modified.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_DIR = r"G:\ai-models\LFM3-1.7B"
HASHLEX_ROOT = Path(r"G:\ai-model-test")
DEFS_PATH = HASHLEX_ROOT / "corpus" / "defs_en.json"
ALPHA_PATH = HASHLEX_ROOT / "corpus" / "alphabet_en.json"
RESULTS_PATH = HASHLEX_ROOT / "exp_lfm_hashlex_results.json"

FULL_ATTN_LAYERS = [2, 6, 10, 14, 18, 22]

PROMPTS: List[Tuple[str, str]] = [
    ("cpu", "What is a CPU? Answer in one short sentence."),
    ("alphabet", "List the English alphabet from A to Z separated by spaces."),
    ("hashlex", "What is HashLex? Answer in one short sentence."),
    ("math_trap", "Compute: 12 lei + 30 MB ="),
    ("math_ok", "Compute: 1 h + 30 min ="),
]
UNKNOWN_PROMPT = ("unknown_fact", "Who won the 1998 World Cup?")

MAX_NEW_TOKENS = 36


# ---------------------------------------------------------------------------
# 1. Real HashLex mathctx verifier via Node
# ---------------------------------------------------------------------------
def call_mathctx(expr: str) -> Dict[str, Any]:
    js = (
        'import { evaluate } from "file:///G:/ai-model-test/src/mathctx.js"; '
        f"console.log(JSON.stringify(evaluate({json.dumps(expr)})));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        return {"status": "ERROR", "reason": proc.stderr.strip() or f"exit {proc.returncode}"}
    return json.loads(proc.stdout.strip())


def extract_compute_expr(prompt: str) -> Optional[str]:
    m = re.search(r"Compute:\s*(.+?)\s*=?\s*$", prompt, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


def format_mathctx_verdict(res: Dict[str, Any]) -> str:
    st = res.get("status")
    if st == "OK":
        unit = f" {res['unit']}" if res.get("unit") else ""
        label = f" [{res['label']}]" if res.get("label") else ""
        return f"[mathctx] OK: {res.get('value')}{unit}{label}"
    if st == "REJECT":
        detail = f" ({res.get('detail')})" if res.get("detail") else ""
        return f"[mathctx] REJECT: {res.get('reason')}{detail}"
    return f"[mathctx] {st}: {res.get('reason', res.get('detail', ''))}"


# ---------------------------------------------------------------------------
# 2. Sparse n-gram token table (TabularLM/WordLM formula over LFM3 token IDs)
# ---------------------------------------------------------------------------
class HashLexTable:
    """Orders [1, 2, 3], priors [1, 2, 4], c0 = 1.0, lambda = n / (n + c0)."""

    def __init__(self, tokenizer, orders: Tuple[int, ...] = (1, 2, 3), c0: float = 1.0):
        self.tok = tokenizer
        self.orders = orders
        self.priors = [2 ** (k - 1) for k in orders]
        self.c0 = c0
        self.eos_id = tokenizer.eos_token_id
        # tables[ctx][order_idx][key_tuple] -> {next_token_id: count}
        self.tables: Dict[str, List[Dict[Tuple[int, ...], Dict[int, int]]]] = {}
        self.totals: Dict[str, List[Dict[Tuple[int, ...], int]]] = {}
        self.ctx_tokens: Dict[str, set] = {}

    def train_sequence(self, ctx: str, text: str) -> None:
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.eos_id is not None:
            ids = ids + [self.eos_id]
        if ctx not in self.tables:
            self.tables[ctx] = [defaultdict(lambda: defaultdict(int)) for _ in self.orders]
            self.totals[ctx] = [defaultdict(int) for _ in self.orders]
            self.ctx_tokens[ctx] = set()
        self.ctx_tokens[ctx].update(ids)
        for i, nxt in enumerate(ids):
            for oi, k in enumerate(self.orders):
                start = i - k
                key = tuple((-1 if j < 0 else ids[j]) for j in range(start, i))
                self.tables[ctx][oi][key][nxt] += 1
                self.totals[ctx][oi][key] += 1

    def load_corpora(self) -> None:
        defs = json.loads(DEFS_PATH.read_text(encoding="utf-8"))
        for entry in defs:
            ctx = entry["ctx"]
            subj = ctx.split(":", 1)[1]
            # Normalize spacing cleanly like natural text: "CPU is ..." / "HashLex is ..."
            text = entry["text"].replace(" .", ".")
            if subj == "alphabet":
                # Keep uppercase A..Z form to match prompt "from A to Z"
                self.train_sequence(ctx, "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z")
            elif subj == "cpu":
                self.train_sequence(ctx, f"A CPU {text}")
                self.train_sequence(ctx, f"CPU {text}")
            elif subj == "hashlex":
                self.train_sequence(ctx, f"HashLex {text}")
            else:
                self.train_sequence(ctx, f"{subj.capitalize()} {text}")
                self.train_sequence(ctx, f"{subj} {text}")

        # Also add alphabet corpus (spaced lowercase/uppercase)
        if ALPHA_PATH.exists():
            alpha_lines = json.loads(ALPHA_PATH.read_text(encoding="utf-8"))
            if alpha_lines:
                self.train_sequence("definition:alphabet_lower", alpha_lines[0])

    def detect_context(self, prompt: str) -> Optional[str]:
        low = prompt.lower()
        if "alphabet" in low and "a to z" in low:
            return "definition:alphabet"
        for ctx in self.tables:
            if not ctx.startswith("definition:"):
                continue
            subj = ctx.split(":", 1)[1]
            if subj.endswith("_lower"):
                continue
            if re.search(rf"\b{re.escape(subj)}\b", low):
                return ctx
        return None

    def score_next(self, ctx: str, gen_ids: List[int]) -> Dict[int, float]:
        if ctx not in self.tables:
            return {}
        cand: Dict[int, float] = defaultdict(float)
        # For the very first generated token (gen_ids == []), match start-of-sequence keys (-1, ...)
        for oi, k in enumerate(self.orders):
            start = len(gen_ids) - k
            key = tuple((-1 if j < 0 else gen_ids[j]) for j in range(start, len(gen_ids)))
            tot = self.totals[ctx][oi].get(key, 0)
            if tot == 0:
                continue
            lam = tot / (tot + self.c0)
            prior = self.priors[oi]
            for tid, cnt in self.tables[ctx][oi][key].items():
                p = cnt / tot
                cand[tid] += prior * lam * p
        return dict(cand)


# ---------------------------------------------------------------------------
# 3. LogitsProcessor injecting HashLex residual + soft attention + NO_RULE
# ---------------------------------------------------------------------------
class HashLexLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        table: HashLexTable,
        ctx: Optional[str],
        prompt_len: int,
        alpha: float = 6.0,
        soft_penalty: float = 0.0,
        abstain_on_no_rule: bool = False,
        conf_floor: float = 0.25,
        eos_id: Optional[int] = None,
    ):
        self.table = table
        self.ctx = ctx
        self.prompt_len = prompt_len
        self.alpha = alpha
        self.soft_penalty = soft_penalty
        self.abstain_on_no_rule = abstain_on_no_rule
        self.conf_floor = conf_floor
        self.eos_id = eos_id
        # Trace stats
        self.total_steps = 0
        self.matched_steps = 0
        self.max_table_score = 0.0
        self.had_nan = False
        self.abstained = False
        self.abstain_reason = ""

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.total_steps += 1
        out = scores.float()
        if not torch.isfinite(out).all():
            self.had_nan = True
            out = torch.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0)

        gen_ids = input_ids[0, self.prompt_len:].tolist()

        # Repetition stop guard (3 identical consecutive tokens)
        if self.abstain_on_no_rule and len(gen_ids) >= 3 and gen_ids[-1] == gen_ids[-2] == gen_ids[-3]:
            if self.eos_id is not None:
                self.abstained = True
                self.abstain_reason = "repeat_loop"
                out.fill_(-1e9)
                out[0, self.eos_id] = 0.0
                return out

        if self.ctx is not None:
            tbl_scores = self.table.score_next(self.ctx, gen_ids)
            if tbl_scores:
                self.matched_steps += 1
                mx = max(tbl_scores.values())
                if mx > self.max_table_score:
                    self.max_table_score = mx
                if self.soft_penalty > 0.0:
                    # Soft attention: penalize tokens absent from active HashLex table
                    pen = math.log(max(self.soft_penalty, 1e-6)) * (self.alpha / 6.0)
                    mask = torch.ones(out.shape[-1], dtype=torch.bool, device=out.device)
                    for tid in tbl_scores:
                        if 0 <= tid < out.shape[-1]:
                            mask[tid] = False
                    out[0, mask] += pen
                for tid, sc in tbl_scores.items():
                    if 0 <= tid < out.shape[-1]:
                        out[0, tid] += self.alpha * sc
                return out

        # Abstention / NO_RULE gate when no HashLex rule matches this prompt/step
        if self.abstain_on_no_rule and self.ctx is None:
            probs = torch.softmax(out[0], dim=-1)
            top_p = float(probs.max().item())
            if top_p < self.conf_floor:
                self.abstained = True
                self.abstain_reason = f"low_conf({top_p:.2f}<{self.conf_floor:.2f})"
                if self.eos_id is not None:
                    out.fill_(-1e9)
                    out[0, self.eos_id] = 0.0
        return out


# ---------------------------------------------------------------------------
# 4. Hook helpers + single-prompt runner
# ---------------------------------------------------------------------------
def attach_zero_hooks(model, mlp_layers: List[int], full_attn_layers: List[int]) -> list:
    handles = []
    layers = model.model.layers

    def _zero_hook(_mod, _inp, output):
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]),) + output[1:]
        return torch.zeros_like(output)

    for idx in mlp_layers:
        handles.append(layers[idx].feed_forward.register_forward_hook(_zero_hook))
    for idx in full_attn_layers:
        if getattr(layers[idx], "is_attention_layer", False):
            handles.append(layers[idx].self_attn.register_forward_hook(_zero_hook))
    return handles


def format_prompt(tokenizer, text: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def run_one(
    model,
    tokenizer,
    table: HashLexTable,
    label: str,
    prompt: str,
    use_hashlex: bool,
    alpha: float = 6.0,
    soft_penalty: float = 0.0,
    abstain_on_no_rule: bool = False,
) -> Dict[str, Any]:
    expr = extract_compute_expr(prompt) if use_hashlex else None
    if expr is not None:
        t0 = time.perf_counter()
        verdict = call_mathctx(expr)
        text = format_mathctx_verdict(verdict)
        dt = time.perf_counter() - t0
        return {
            "label": label,
            "output": text,
            "tokens": 0,
            "sec": round(dt, 3),
            "tok_s": 0.0,
            "ctx": "mathctx",
            "matched_steps": 0,
            "total_steps": 0,
            "had_nan": False,
            "abstained": verdict.get("status") != "OK",
            "abstain_reason": verdict.get("reason", ""),
        }

    rendered = format_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt").to("cuda")
    in_len = inputs["input_ids"].shape[-1]

    ctx = table.detect_context(prompt) if use_hashlex else None
    proc = None
    lp = None
    if use_hashlex:
        proc = HashLexLogitsProcessor(
            table=table,
            ctx=ctx,
            prompt_len=in_len,
            alpha=alpha,
            soft_penalty=soft_penalty,
            abstain_on_no_rule=abstain_on_no_rule,
            eos_id=tokenizer.eos_token_id,
        )
        lp = LogitsProcessorList([proc])

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=False,
            logits_processor=lp,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    gen_ids = out[0, in_len:]
    n_tok = int(gen_ids.shape[-1])
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if proc is not None and proc.abstained:
        prefix = f"[NO_RULE / LOW_CONFIDENCE: {proc.abstain_reason}]"
        text = f"{prefix} {text}".strip()

    return {
        "label": label,
        "output": text,
        "tokens": n_tok,
        "sec": round(dt, 2),
        "tok_s": round(n_tok / dt, 1) if dt > 0 else 0.0,
        "ctx": ctx,
        "matched_steps": proc.matched_steps if proc else 0,
        "total_steps": proc.total_steps if proc else 0,
        "max_table_score": round(proc.max_table_score, 2) if proc else 0.0,
        "had_nan": proc.had_nan if proc else False,
        "abstained": proc.abstained if proc else False,
        "abstain_reason": proc.abstain_reason if proc else "",
    }


def main() -> int:
    print(f"python: {sys.version.split()[0]} | torch: {torch.__version__} | transformers: {transformers.__version__}")
    print(f"device: cuda ({torch.cuda.get_device_name(0)}) | model: {MODEL_DIR}")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to("cuda").eval()
    print(f"model loaded in {time.perf_counter() - t0:.2f}s")

    table = HashLexTable(tokenizer)
    table.load_corpora()
    print(f"HashLexTable trained on {len(table.tables)} contexts from defs_en.json + alphabet_en.json\n")

    steps_cfg = [
        {"id": "step0_baseline", "title": "Step 0: Baseline LFM3-1.7B intact (no HashLex)", "mlp": [], "attn": [], "hashlex": False},
        {"id": "step1_intact_hx", "title": "Step 1: LFM3-1.7B intact + HashLex (alpha=6.0, mathctx)", "mlp": [], "attn": [], "hashlex": True, "alpha": 6.0, "soft": 0.0, "abstain": False},
        {"id": "step2_mlp20_23_naked", "title": "Step 2a: Light MLP lobotomy (20..23 = 0) NAKED", "mlp": list(range(20, 24)), "attn": [], "hashlex": False},
        {"id": "step2_mlp20_23_hx", "title": "Step 2b: Light MLP lobotomy (20..23 = 0) + HashLex", "mlp": list(range(20, 24)), "attn": [], "hashlex": True, "alpha": 6.0, "soft": 0.1, "abstain": False},
        {"id": "step3_mlp12_23_naked", "title": "Step 3a: Half MLP lobotomy (12..23 = 0) NAKED", "mlp": list(range(12, 24)), "attn": [], "hashlex": False},
        {"id": "step3_mlp12_23_hx", "title": "Step 3b: Half MLP lobotomy (12..23 = 0) + HashLex", "mlp": list(range(12, 24)), "attn": [], "hashlex": True, "alpha": 6.0, "soft": 0.1, "abstain": False},
        {"id": "step4_mlp0_23_naked", "title": "Step 4a: Extreme MLP lobotomy (ALL 24 MLPs = 0) NAKED", "mlp": list(range(24)), "attn": [], "hashlex": False},
        {"id": "step4_mlp0_23_hx", "title": "Step 4b: Extreme MLP lobotomy (ALL 24 MLPs = 0) + HashLex", "mlp": list(range(24)), "attn": [], "hashlex": True, "alpha": 8.0, "soft": 0.05, "abstain": False},
        {"id": "step5_local_naked", "title": "Step 5a: Local-only (all 6 full_attn + MLP 12..23 = 0) NAKED", "mlp": list(range(12, 24)), "attn": FULL_ATTN_LAYERS, "hashlex": False},
        {"id": "step5_local_hx", "title": "Step 5b: Local-only (all 6 full_attn + MLP 12..23 = 0) + HashLex", "mlp": list(range(12, 24)), "attn": FULL_ATTN_LAYERS, "hashlex": True, "alpha": 8.0, "soft": 0.05, "abstain": False},
        {"id": "step6_max_hx", "title": "Step 6: Max HashLex takeover (ALL 24 MLP + ALL 6 full_attn = 0, alpha=18.0, soft=0.05, mathctx, NO_RULE)", "mlp": list(range(24)), "attn": FULL_ATTN_LAYERS, "hashlex": True, "alpha": 18.0, "soft": 0.05, "abstain": True, "extra_unknown": True},
    ]

    all_results: Dict[str, Any] = {
        "model": MODEL_DIR,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "steps": [],
    }

    t_all = time.perf_counter()
    for cfg in steps_cfg:
        print("=" * 84)
        print(cfg["title"])
        handles = attach_zero_hooks(model, cfg["mlp"], cfg["attn"])
        step_runs = []
        try:
            prompt_list = list(PROMPTS)
            if cfg.get("extra_unknown"):
                prompt_list.append(UNKNOWN_PROMPT)
            for label, prompt in prompt_list:
                res = run_one(
                    model=model,
                    tokenizer=tokenizer,
                    table=table,
                    label=label,
                    prompt=prompt,
                    use_hashlex=cfg["hashlex"],
                    alpha=cfg.get("alpha", 6.0),
                    soft_penalty=cfg.get("soft", 0.0),
                    abstain_on_no_rule=cfg.get("abstain", False),
                )
                step_runs.append(res)
                tag = f" [match {res['matched_steps']}/{res['total_steps']}]" if res["ctx"] and res["ctx"] != "mathctx" else ""
                if res["ctx"] == "mathctx":
                    tag = " [mathctx]"
                if res["had_nan"]:
                    tag += " [NAN!]"
                short = res["output"].replace("\n", " ")
                if len(short) > 130:
                    short = short[:127] + "..."
                print(f"  {label:12s} ({res['sec']:.2f}s){tag}: {short}")
        finally:
            for h in handles:
                h.remove()
        all_results["steps"].append({
            "id": cfg["id"],
            "title": cfg["title"],
            "zeroed_mlp": cfg["mlp"],
            "zeroed_full_attn": cfg["attn"],
            "hashlex": cfg["hashlex"],
            "runs": step_runs,
        })

    total_sec = time.perf_counter() - t_all
    all_results["total_sec"] = round(total_sec, 2)
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 84)
    print(f"DONE in {total_sec:.1f}s -> saved {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
