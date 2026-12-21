"""Pure-Python Byte-Patch HashLex prototype (BLT-inspired, ZERO BPE tokenizer).

Reads raw UTF-8 bytes (0..255), trains a lightweight byte n-gram entropy model
on the HashLex English corpora, dynamically segments any text into variable-length
patches wherever next-byte Shannon entropy spikes above a threshold, and performs
typo-resilient lookup against defs_en.json using dynamic byte patches + byte 3-grams.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

CORPUS_DIR = Path(r"G:\ai-model-test\corpus")
OUT_JSON = Path(r"G:\ai-model-test\exp_byte_patch_demo.json")


class ByteEntropyModel:
    """Raw UTF-8 byte n-gram entropy estimator (order = context length in bytes)."""

    def __init__(self, order: int = 4):
        self.order = order
        self.ctx_counts: Dict[bytes, Counter] = defaultdict(Counter)
        self.ctx_totals: Dict[bytes, int] = defaultdict(int)
        self.global_counts: Counter = Counter()
        self.global_total = 0

    def train_texts(self, texts: List[str]) -> int:
        total_bytes = 0
        for txt in texts:
            b = txt.lower().encode("utf-8", errors="replace")
            total_bytes += len(b)
            for i in range(len(b)):
                nxt = b[i]
                self.global_counts[nxt] += 1
                self.global_total += 1
                for k in range(1, min(self.order, i) + 1):
                    ctx = b[i - k : i]
                    self.ctx_counts[ctx][nxt] += 1
                    self.ctx_totals[ctx] += 1
        return total_bytes

    def next_entropy(self, ctx: bytes) -> float:
        """Shannon entropy H(b_t | ctx) in bits (0..8), falling back to shorter contexts."""
        for k in range(min(self.order, len(ctx)), 0, -1):
            c = ctx[-k:]
            tot = self.ctx_totals.get(c, 0)
            if tot >= 3:
                ent = 0.0
                for cnt in self.ctx_counts[c].values():
                    p = cnt / tot
                    ent -= p * math.log2(p)
                return ent
        if self.global_total == 0:
            return 8.0
        ent = 0.0
        for cnt in self.global_counts.values():
            p = cnt / self.global_total
            ent -= p * math.log2(p)
        return ent

    def patch_bytes(
        self,
        text: str,
        entropy_threshold: float = 2.6,
        min_patch: int = 2,
        max_patch: int = 12,
    ) -> List[Tuple[bytes, float]]:
        """Segment raw UTF-8 bytes into variable-length patches on entropy spikes."""
        raw = text.encode("utf-8", errors="replace")
        if not raw:
            return []
        patches: List[Tuple[bytes, float]] = []
        start = 0
        cur_entropies: List[float] = []
        for i in range(len(raw)):
            ent = self.next_entropy(raw[:i])
            cur_len = i - start
            # Split BEFORE a high-entropy byte (BLT-style) once min_patch is met,
            # or force a split at max_patch.
            if cur_len >= max_patch or (cur_len >= min_patch and ent >= entropy_threshold):
                avg_e = sum(cur_entropies) / max(1, len(cur_entropies))
                patches.append((raw[start:i], round(avg_e, 3)))
                start = i
                cur_entropies = []
            cur_entropies.append(ent)
        if start < len(raw):
            avg_e = sum(cur_entropies) / max(1, len(cur_entropies))
            patches.append((raw[start:], round(avg_e, 3)))
        return patches


def _byte_ngrams(b: bytes, n: int = 3) -> Set[bytes]:
    bl = b.lower()
    if len(bl) < n:
        return {bl} if bl else set()
    return {bl[i : i + n] for i in range(len(bl) - n + 1)}


def _byte_bag_dice(a: bytes, b: bytes) -> float:
    """Multiset 1-gram Dice similarity (handles character transpositions like msuic -> music)."""
    ca = Counter(a.lower())
    cb = Counter(b.lower())
    if not ca or not cb:
        return 0.0
    overlap = sum((ca & cb).values())
    return 2.0 * overlap / (sum(ca.values()) + sum(cb.values()))


class BytePatchKB:
    """Tokenizer-free KB using dynamic byte patches + byte 3-grams for typo resilience."""

    def __init__(self, entropy_model: ByteEntropyModel):
        self.model = entropy_model
        self.entries: List[Dict[str, Any]] = []

    def index_defs(self, defs_path: Path) -> int:
        data = json.loads(defs_path.read_text(encoding="utf-8"))
        for item in data:
            ctx = item.get("ctx", "")
            if not ctx.startswith("definition:"):
                continue
            subj = ctx.split(":", 1)[1].lower()
            text = item.get("text", "").replace(" .", ".").strip()
            subj_b = subj.encode("utf-8")
            full_b = (subj + " " + text).encode("utf-8")
            patches = {p.lower() for p, _ in self.model.patch_bytes(subj)}
            self.entries.append(
                {
                    "subj": subj,
                    "text": text,
                    "subj_b": subj_b,
                    "subj_3g": _byte_ngrams(subj_b, 3),
                    "subj_2g": _byte_ngrams(subj_b, 2),
                    "body_3g": _byte_ngrams(full_b, 3),
                    "patches": patches,
                }
            )
        return len(self.entries)

    def lookup(self, query: str) -> Dict[str, Any]:
        qb = query.lower().strip().encode("utf-8", errors="replace")
        q_patches = {p.lower() for p, _ in self.model.patch_bytes(query)}
        q_words = [w.encode("utf-8") for w in qb.decode("utf-8", "ignore").replace("?", " ").replace(".", " ").split() if len(w) >= 3]
        if not q_words:
            q_words = [qb]
        q_3g = _byte_ngrams(qb, 3)

        best_score = 0.0
        best_entry = None
        for entry in self.entries:
            # Direct byte containment bonus (exact or minor typo prefix/suffix)
            exact_bonus = 0.6 if entry["subj_b"] in q_words else 0.0
            # Patch overlap bonus
            p_ov = len(entry["patches"] & q_patches) / max(1, len(entry["patches"]))
            # Best word-level byte 2-gram / 3-gram Dice score (handles typos like "prcessor", "hashlx", "comptuer")
            best_w = 0.0
            for qw in q_words:
                w3 = _byte_ngrams(qw, 3)
                e3 = entry["subj_3g"]
                d3 = (2.0 * len(w3 & e3) / (len(w3) + len(e3))) if (w3 and e3) else 0.0
                w2 = _byte_ngrams(qw, 2)
                e2 = entry["subj_2g"]
                d2 = (2.0 * len(w2 & e2) / (len(w2) + len(e2))) if (w2 and e2) else 0.0
                d1 = _byte_bag_dice(qw, entry["subj_b"])
                best_w = max(best_w, 0.45 * d3 + 0.35 * d2 + 0.20 * d1)
            body_ov = len(q_3g & entry["body_3g"]) / max(1, min(len(q_3g), len(entry["body_3g"])))
            score = exact_bonus + 0.70 * best_w + 0.15 * p_ov + 0.15 * body_ov
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is None or best_score < 0.33:
            return {"hit": False, "score": round(best_score, 3), "subj": None, "answer": None}
        label = "HashLex" if best_entry["subj"] == "hashlex" else best_entry["subj"].upper() if len(best_entry["subj"]) <= 3 else best_entry["subj"].capitalize()
        return {
            "hit": True,
            "score": round(best_score, 3),
            "subj": best_entry["subj"],
            "answer": f"{label} {best_entry['text']}",
        }


def load_corpus_texts() -> List[str]:
    texts: List[str] = []
    base_p = CORPUS_DIR / "base_en.json"
    if base_p.exists():
        words = json.loads(base_p.read_text(encoding="utf-8"))
        # Repeat common sentences and join words so entropy captures English morphology
        texts.append(" ".join(words))
    defs_p = CORPUS_DIR / "defs_en.json"
    if defs_p.exists():
        for e in json.loads(defs_p.read_text(encoding="utf-8")):
            subj = e.get("ctx", "").split(":", 1)[-1]
            texts.append(f"{subj} {e.get('text', '')}")
    chat_p = CORPUS_DIR / "chat_en.json"
    if chat_p.exists():
        chat_data = json.loads(chat_p.read_text(encoding="utf-8"))
        if isinstance(chat_data, list):
            for e in chat_data:
                if isinstance(e, dict):
                    for k in ("pattern", "reply", "text"):
                        if isinstance(e.get(k), str):
                            texts.append(e[k])
                    if isinstance(e.get("patterns"), list):
                        texts.extend(str(x) for x in e["patterns"])
                    if isinstance(e.get("replies"), list):
                        texts.extend(str(x) for x in e["replies"])
    return texts


def main() -> int:
    t0 = time.perf_counter()
    texts = load_corpus_texts()
    model = ByteEntropyModel(order=4)
    n_bytes = model.train_texts(texts)
    train_ms = round((time.perf_counter() - t0) * 1000, 2)

    kb = BytePatchKB(model)
    n_defs = kb.index_defs(CORPUS_DIR / "defs_en.json")

    samples = [
        ("clean_english", "the central processor that executes the instructions of programs"),
        ("typos", "the cntral prcessor tht excutes teh instrctions of prgrms"),
        ("ro_en_hybrid", "ce este hashlex si cum functioneaza cache langa cpu?"),
        ("python_code", "def f(x): return {'ok':True,'v':[i*i for i in range(5)]}"),
    ]

    print(f"Trained ByteEntropyModel(order=4) on {n_bytes:,} bytes in {train_ms} ms | indexed {n_defs} defs")
    print("\n=== DYNAMIC BYTE PATCHING (BLT-style) ===")
    patch_stats = []
    for name, text in samples:
        patches = model.patch_bytes(text, entropy_threshold=2.6, min_patch=2, max_patch=12)
        b_len = len(text.encode("utf-8"))
        ratio = round(b_len / max(1, len(patches)), 2)
        preview = " | ".join(p.decode("utf-8", errors="replace") for p, _ in patches[:10])
        print(f"[{name:13s}] bytes={b_len:2d} patches={len(patches):2d} bytes/patch={ratio:4.2f} | {preview}")
        patch_stats.append(
            {
                "name": name,
                "bytes": b_len,
                "patches": len(patches),
                "bytes_per_patch": ratio,
                "preview": [p.decode("utf-8", errors="replace") for p, _ in patches],
            }
        )

    queries = [
        ("what is a cpu?", "cpu"),
        ("whut is hashlx?", "hashlex"),
        ("define comptuer", "computer"),
        ("what is internt?", "internet"),
        ("ce este wter?", "water"),
        ("explain bioss startup", "bios"),
        ("what is cached memry?", "cache"),
        ("what is a gppu?", "gpu"),
        ("what is ssd disk?", "ssd"),
        ("ce este msuic?", "music"),
    ]

    print("\n=== TYPO-RESILIENT ZERO-TOKENIZER LOOKUP ===")
    hits = 0
    q_results = []
    for q, expected in queries:
        t1 = time.perf_counter()
        res = kb.lookup(q)
        ms = round((time.perf_counter() - t1) * 1000, 3)
        ok = res["hit"] and res["subj"] == expected
        if ok:
            hits += 1
        print(f"[{'OK' if ok else 'MISS':4s}] {q:24s} -> {res['subj']} (score={res['score']}, {ms} ms)")
        q_results.append({"query": q, "expected": expected, "got": res["subj"], "score": res["score"], "ms": ms, "ok": ok})

    acc = f"{hits}/{len(queries)} ({100.0 * hits / len(queries):.1f}%)"
    print(f"\nAccuracy: {acc}")

    report = {
        "trained_bytes": n_bytes,
        "train_ms": train_ms,
        "indexed_defs": n_defs,
        "patch_stats": patch_stats,
        "typo_lookup_accuracy": acc,
        "queries": q_results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
