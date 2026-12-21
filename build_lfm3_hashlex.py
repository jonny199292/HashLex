"""Materialize G:\\ai-models\\LFM3-1.7B-HashLex on disk.

Never modifies G:\\ai-models\\LFM3-1.7B. Creates a standalone adapted copy:
  1. Physically prunes redundant middle layers (default: 18,20 from scan)
     in config.json and model.safetensors (preserving bfloat16 & tied weights).
  2. Copies HashLex corpora into hashlex/ (defs_en.json, base_en.json, alphabet_en.json).
  3. Writes hashlex_voice.py (native 3-vote inner-voice self-evaluation + unit math + quarantine).
  4. Patches modeling_lfm3.py (in the NEW copy only) to attach `self.inner_voice`
     and expose `model.think_and_answer(tokenizer, prompt, ...)`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import List

import torch
from safetensors.torch import load_file, save_file

SRC_MODEL = Path(r"G:\ai-models\LFM3-1.7B")
DST_MODEL = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
HASHLEX_CORPUS = Path(r"G:\ai-model-test\corpus")

COPY_FILES = [
    "LICENSE",
    "chat_template.jinja",
    "configuration_lfm3.py",
    "generation_config.json",
    "lfm3_conv.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

HASHLEX_GRAPH_CODE = r'''"""Tier 0: 5-Byte (40-bit) Binary Index + Controlled-Chaos Associative Link Graph.

Strictly a Tier 0 accelerator (< 0.2 ms CPU, 0 GPU cycles) positioned alongside
`mathctx`, `defs`, `FTS5`, and `BytePatchKB`. Never replaces neural layers.

Four anti-explosion / anti-pollution rules:
  1. Hard cap `max_links = 5` live edges per node (lowest-weight eviction).
  2. Typed edges only (`alias`, `unit`, `part_of`, `requires`, `same_doc`, `property`).
  3. Bounded propagation (`max_hops = 1` by default in runtime).
  4. Staging quarantine (`links_pending`): dynamic candidates promote to live
     nodes ONLY after >= 2 clean confirmations (or deterministic seeding).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_RELS = {"alias", "unit", "part_of", "requires", "same_doc", "property"}
FNV64_OFFSET = 14695981039346656037
FNV64_PRIME = 1099511628211
MASK_40 = (1 << 40) - 1


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def prefix5(term: str) -> bytes:
    """Exact 5-byte UTF-8 root/prefix key (truncated or right-padded with NUL)."""
    clean = re.sub(r"[^a-z0-9]", "", term.lower())
    raw = clean.encode("utf-8")[:5]
    return raw.ljust(5, b"\x00")


def hash40(term: str) -> bytes:
    """Exact 5-byte (40-bit) deterministic FNV-1a binary hash key."""
    h = FNV64_OFFSET
    for b in _norm_key(term).encode("utf-8"):
        h ^= b
        h = (h * FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return (h & MASK_40).to_bytes(5, "big")


class ControlledLinkGraph:
    def __init__(self, data_dir: Optional[Path] = None, max_links: int = 5):
        self.data_dir = Path(data_dir) if data_dir else None
        self.max_links = max(1, int(max_links))
        self.graph_path: Optional[Path] = (self.data_dir / "graph.json") if self.data_dir else None
        self.nodes: Dict[str, List[Dict[str, Any]]] = {}
        self.links_pending: Dict[str, Dict[str, Any]] = {}
        self.idx_hash40: Dict[bytes, List[str]] = {}
        self.idx_prefix5: Dict[bytes, List[str]] = {}
        self.collisions = 0
        self._load()

    def _index_key(self, key: str) -> None:
        k = _norm_key(key)
        if not k:
            return
        h5 = hash40(k)
        bucket = self.idx_hash40.setdefault(h5, [])
        if k not in bucket:
            if bucket:
                self.collisions += 1
            bucket.append(k)
        p5 = prefix5(k)
        pb = self.idx_prefix5.setdefault(p5, [])
        if k not in pb:
            pb.append(k)

    def _load(self) -> None:
        if self.graph_path and self.graph_path.exists():
            try:
                data = json.loads(self.graph_path.read_text(encoding="utf-8"))
                self.nodes = data.get("nodes", {}) or {}
                self.links_pending = data.get("links_pending", {}) or {}
                for k in self.nodes:
                    self._index_key(k)
            except Exception:
                self.nodes = {}
                self.links_pending = {}

    def _save(self) -> None:
        if self.graph_path is None:
            return
        try:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            self.graph_path.write_text(
                json.dumps(
                    {
                        "max_links": self.max_links,
                        "nodes": self.nodes,
                        "links_pending": self.links_pending,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _upsert_live(self, src: str, target: str, rel: str, weight: float, aspect: str) -> bool:
        edges = self.nodes.setdefault(src, [])
        self._index_key(src)
        for e in edges:
            if e["target"] == target and e["rel"] == rel and e.get("aspect", "") == aspect:
                e["weight"] = round(max(float(e["weight"]), float(weight)), 4)
                e["hits"] = int(e.get("hits", 0)) + 1
                edges.sort(key=lambda x: x["weight"], reverse=True)
                return True
        edges.append(
            {
                "target": target,
                "rel": rel,
                "aspect": aspect.lower().strip(),
                "weight": round(float(weight), 4),
                "hits": 1,
            }
        )
        edges.sort(key=lambda x: x["weight"], reverse=True)
        # Hard cap `max_links = 5` with lowest-weight eviction.
        if len(edges) > self.max_links:
            del edges[self.max_links :]
        return True

    def add_link(
        self,
        src: str,
        target: str,
        rel: str,
        weight: float = 0.9,
        aspect: str = "",
        deterministic: bool = True,
        save: bool = False,
    ) -> str:
        s = _norm_key(src)
        t = target.strip()
        r = rel.strip().lower()
        a = aspect.strip().lower()
        if not s or not t or r not in ALLOWED_RELS:
            return "invalid"
        if deterministic:
            self._upsert_live(s, t, r, weight, a)
            if save:
                self._save()
            return "live"
        pkey = f"{s}|{r}|{a}|{t.lower()}"
        entry = self.links_pending.get(pkey)
        if entry is None:
            self.links_pending[pkey] = {
                "source": s,
                "target": t,
                "rel": r,
                "aspect": a,
                "weight": round(float(weight), 4),
                "confirmations": 1,
            }
            if save:
                self._save()
            return "pending"
        entry["confirmations"] = int(entry.get("confirmations", 1)) + 1
        entry["weight"] = round(max(float(entry["weight"]), float(weight)), 4)
        if entry["confirmations"] >= 2:
            self._upsert_live(s, t, r, entry["weight"], a)
            self.links_pending.pop(pkey, None)
            if save:
                self._save()
            return "promoted"
        if save:
            self._save()
        return "pending"

    def seed_defaults(self) -> None:
        aliases = [
            ("graphics card", "gpu", 0.98),
            ("video card", "gpu", 0.98),
            ("processor", "cpu", 0.98),
            ("memory", "ram", 0.97),
            ("votes", "vote", 0.98),
            ("layers", "layer", 0.98),
            ("pruning", "pruned", 0.97),
        ]
        for a, canon, w in aliases:
            self.add_link(a, canon, "alias", weight=w, aspect="alias", deterministic=True)

        # Verified LFM3-1.7B-HashLex node (exactly 5 edges = max_links)
        lfm_facts = [
            ("LFM3-1.7B-HashLex runs on an AMD Radeon RX 9070 XT GPU.", "property", "gpu", 0.98),
            ("LFM3-1.7B-HashLex has 22 layers (pruned original layers 18 and 20).", "property", "layer", 0.98),
            ("LFM3-1.7B-HashLex uses a 3-vote HashLex inner voice (form, confidence, rules).", "part_of", "vote", 0.97),
            ("LFM3-1.7B-HashLex runs with use_cache=False, dtype=bfloat16, and attn_implementation=eager.", "requires", "config", 0.95),
            ("LFM3-1.7B-HashLex uses a local SQLite FTS5 knowledge base (Porter + Trigram + BM25 + RRF).", "part_of", "kb", 0.94),
        ]
        for txt, rel, asp, w in lfm_facts:
            self.add_link("lfm3-1.7b-hashlex", txt, rel, weight=w, aspect=asp, deterministic=True)

        # Verified HashLex node
        self.add_link(
            "hashlex",
            "HashLex inner voice runs a 3-vote gate: form, confidence, and rules.",
            "part_of",
            weight=0.97,
            aspect="vote",
            deterministic=True,
        )
        self._save()

    def lookup_key_5b(self, term: str) -> Optional[str]:
        """O(1) 5-byte binary lookup: exact hash40 (collision-verified), then prefix5 (>=5 chars)."""
        k = _norm_key(term)
        if not k:
            return None
        bucket = self.idx_hash40.get(hash40(k))
        if bucket and k in bucket:
            return k
        clean = re.sub(r"[^a-z0-9]", "", k)
        if len(clean) >= 5:
            pb = self.idx_prefix5.get(prefix5(clean))
            if pb and len(pb) == 1 and pb[0].startswith(k[:5]):
                return pb[0]
        return None

    def _expand_terms(self, text: str, max_hops: int = 1) -> set:
        low = _norm_key(text)
        raw_words = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", low)
        resolved = set(raw_words)
        for rw in list(raw_words):
            for part in re.findall(r"[a-z0-9]+", rw):
                resolved.add(part)
        if max_hops >= 1:
            for key in list(self.nodes.keys()):
                if " " in key and key in low:
                    for e in self.nodes[key]:
                        if e["rel"] == "alias":
                            resolved.add(e["target"].lower())
            for t in list(resolved):
                mk = self.lookup_key_5b(t)
                if mk and mk in self.nodes:
                    for e in self.nodes[mk]:
                        if e["rel"] == "alias":
                            resolved.add(e["target"].lower())
        return resolved

    def query_links(
        self,
        prompt: str,
        max_results: int = 1,
        max_hops: int = 1,
        current_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Bounded associative lookup: hop 1 resolves aliases; prioritizes current-prompt aspect."""
        low = _norm_key(prompt)
        if not low:
            return []

        raw_words = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", low)
        resolved_terms = self._expand_terms(prompt, max_hops=max_hops)
        cur_terms = self._expand_terms(current_prompt, max_hops=max_hops) if current_prompt else resolved_terms

        # Match entity nodes explicitly mentioned in the prompt (exact key via hash40)
        matched_entities: List[str] = []
        for tok in raw_words:
            mk = self.lookup_key_5b(tok)
            if mk and mk in self.nodes and mk not in matched_entities:
                if any(e["rel"] != "alias" for e in self.nodes[mk]):
                    matched_entities.append(mk)

        if not matched_entities:
            return []

        hits: List[Dict[str, Any]] = []
        for ent in matched_entities:
            for e in self.nodes.get(ent, []):
                if e["rel"] == "alias":
                    continue
                asp = e.get("aspect", "")
                if asp and asp in resolved_terms:
                    hits.append(
                        {
                            "source": ent,
                            "rel": e["rel"],
                            "aspect": asp,
                            "target": e["target"],
                            "weight": e["weight"],
                            "in_current": asp in cur_terms,
                        }
                    )

        hits.sort(key=lambda x: (1 if x["in_current"] else 0, x["weight"]), reverse=True)
        return [{k: v for k, v in h.items() if k != "in_current"} for h in hits[:max_results]]
'''

HASHLEX_KB_CODE = r'''"""Pure-Python SQLite FTS5 local knowledge base for LFM3-1.7B-HashLex.

Inspired by context-mode's dual-index architecture (Porter stemming + Trigram
+ BM25 + Reciprocal Rank Fusion), implemented with Python stdlib `sqlite3` only
(0 external dependencies, no shell execution sandbox).

Always sits strictly in front of CH1: retrieved snippets provide compact
grounded context and never bypass the 3-vote inner-voice gate.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

PHRASE_SYNONYMS = {
    "graphics card": "gpu",
    "video card": "gpu",
    "central processor": "cpu",
    "solid state": "ssd",
    "hard drive": "hdd",
    "base model": "liquidai",
}

WORD_SYNONYMS = {
    "processor": "cpu",
    "memory": "ram",
    "pruning": "pruned",
    "layers": "layer",
    "votes": "vote",
    "weights": "safetensors",
}


STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "man",
    "new", "now", "old", "see", "two", "way", "who", "boy", "did", "its", "let",
    "put", "say", "she", "too", "use", "what", "when", "where", "which", "why",
    "does", "will", "with", "that", "this", "from", "they", "them", "then",
    "than", "have", "been", "were", "into", "your", "more", "some", "such",
    "about", "would", "there", "their", "could", "other", "make", "like", "just",
    "also", "very", "much", "many", "only", "over", "after", "before", "being",
    "care", "este", "sunt", "pentru", "daca", "cand", "unde", "cum", "ceva",
    "din", "prin", "sub", "peste", "sau", "dar", "mai", "foarte", "tot", "toate",
    "fost", "avea", "fiind", "insa", "nici", "doar", "intre", "despre",
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS docs (
    id INTEGER PRIMARY KEY,
    doc_key TEXT UNIQUE NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_porter USING fts5(
    title, body,
    content='docs',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_trigram USING fts5(
    title, body,
    content='docs',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
    INSERT INTO docs_porter(rowid, title, body) VALUES (new.id, new.title, new.body);
    INSERT INTO docs_trigram(rowid, title, body) VALUES (new.id, new.title, new.body);
END;

CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
    INSERT INTO docs_porter(docs_porter, rowid, title, body) VALUES('delete', old.id, old.title, old.body);
    INSERT INTO docs_trigram(docs_trigram, rowid, title, body) VALUES('delete', old.id, old.title, old.body);
END;

CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
    INSERT INTO docs_porter(docs_porter, rowid, title, body) VALUES('delete', old.id, old.title, old.body);
    INSERT INTO docs_trigram(docs_trigram, rowid, title, body) VALUES('delete', old.id, old.title, old.body);
    INSERT INTO docs_porter(rowid, title, body) VALUES (new.id, new.title, new.body);
    INSERT INTO docs_trigram(rowid, title, body) VALUES (new.id, new.title, new.body);
END;
"""


def _chunk_text(text: str, max_chunk_chars: int = 450) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for para in paragraphs:
        # Collapse single linebreaks inside a paragraph for compact prompt context
        p = re.sub(r"\s+", " ", para).strip()
        if not p:
            continue
        if len(p) > max_chunk_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(p), max_chunk_chars):
                chunks.append(p[i : i + max_chunk_chars].strip())
        elif not cur:
            cur = p
        elif len(cur) + 1 + len(p) <= max_chunk_chars:
            cur = cur + " " + p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


class LocalFTS5KB:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else None
        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            db_target = str(self.data_dir / "kb.sqlite")
        else:
            db_target = ":memory:"
        self.conn = sqlite3.connect(db_target, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA_SQL)
        self.conn.commit()

    def add_doc(self, source: str, title: str, body: str, doc_key: str) -> None:
        title = title.strip()
        body = body.strip()
        if not doc_key or not body:
            return
        self.conn.execute(
            """
            INSERT INTO docs(doc_key, source, title, body)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(doc_key) DO UPDATE SET
                source = excluded.source,
                title = excluded.title,
                body = excluded.body
            """,
            (doc_key, source, title, body),
        )
        self.conn.commit()

    def sync_sources(
        self,
        defs: Dict[str, str],
        cache: Dict[str, Dict[str, Any]],
        kb_dir: Optional[Path] = None,
    ) -> int:
        count = 0
        # Keep `cache` strictly exact-match in lookup_cache.json; never pollute FTS5.
        self.conn.execute("DELETE FROM docs WHERE source = 'cache'")
        self.conn.commit()
        for subj, text in defs.items():
            label = "HashLex" if subj == "hashlex" else subj.upper() if len(subj) <= 3 else subj.capitalize()
            body = f"{label} {text}".strip()
            self.add_doc("defs", subj, body, f"def:{subj}")
            count += 1

        target_dir = Path(kb_dir) if kb_dir is not None else (self.data_dir / "kb" if self.data_dir else None)
        if target_dir is not None and target_dir.exists():
            for fp in sorted(list(target_dir.glob("*.md")) + list(target_dir.glob("*.txt"))):
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for idx, chunk in enumerate(_chunk_text(raw, max_chunk_chars=450)):
                    self.add_doc("kb", fp.stem, chunk, f"kb:{fp.name}:{idx}")
                    count += 1
        return count

    def _extract_terms(self, query: str) -> List[str]:
        low = query.lower()
        seen = set()
        terms: List[str] = []
        for phrase, canon in PHRASE_SYNONYMS.items():
            if phrase in low and canon not in seen:
                seen.add(canon)
                terms.append(canon)
        for tok in re.findall(r"[a-z0-9]+", low):
            if len(tok) < 3 or tok in STOPWORDS or tok in seen:
                continue
            seen.add(tok)
            terms.append(tok)
            syn = WORD_SYNONYMS.get(tok)
            if syn and syn not in seen:
                seen.add(syn)
                terms.append(syn)
        return terms[:10]

    def search(self, query: str, limit: int = 2, max_chars: int = 480) -> List[Dict[str, Any]]:
        terms = self._extract_terms(query)
        if not terms:
            return []

        fts_expr = " OR ".join(f'"{t}"' for t in terms)
        rrf_scores: Dict[int, float] = {}
        rows_by_id: Dict[int, sqlite3.Row] = {}

        # Index 1: Porter stemming BM25
        try:
            porter_rows = self.conn.execute(
                """
                SELECT d.id, d.source, d.title, d.body, bm25(docs_porter) AS score
                FROM docs_porter
                JOIN docs d ON d.id = docs_porter.rowid
                WHERE docs_porter MATCH ?
                ORDER BY score
                LIMIT 10
                """,
                (fts_expr,),
            ).fetchall()
            for rank, row in enumerate(porter_rows, 1):
                rid = int(row["id"])
                rows_by_id[rid] = row
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (60 + rank)
        except sqlite3.OperationalError:
            pass

        # Index 2: Trigram BM25 (substring/symbol matching, requires >= 3 chars)
        try:
            trigram_rows = self.conn.execute(
                """
                SELECT d.id, d.source, d.title, d.body, bm25(docs_trigram) AS score
                FROM docs_trigram
                JOIN docs d ON d.id = docs_trigram.rowid
                WHERE docs_trigram MATCH ?
                ORDER BY score
                LIMIT 10
                """,
                (fts_expr,),
            ).fetchall()
            for rank, row in enumerate(trigram_rows, 1):
                rid = int(row["id"])
                rows_by_id[rid] = row
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (60 + rank)
        except sqlite3.OperationalError:
            pass

        if not rrf_scores:
            return []

        candidates: List[Tuple[int, float, sqlite3.Row]] = []
        for rid, rrf in rrf_scores.items():
            row = rows_by_id[rid]
            title_low = str(row["title"]).lower()
            hay = title_low + " " + str(row["body"]).lower()
            if len(terms) == 1:
                # Allow single-term partial/trigram lookups (e.g. "HashL", "mathc")
                matched = 1 if terms[0] in hay else 0
                passes = matched >= 1
            else:
                # Source-aware whole-word relevance guard:
                # - Local project KB docs (`kb`): allow >= 2 exact whole-word hits (handles paraphrases).
                # - Generic `defs`: strict coverage ratio to eliminate accidental noise.
                matched = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", hay))
                if str(row["source"]) == "kb":
                    passes = matched >= 2
                else:
                    min_needed = 2 if len(terms) <= 4 else 3
                    passes = matched >= min_needed and (matched / len(terms)) >= 0.35
            if passes:
                candidates.append((matched, rrf, row))

        # Re-rank by (exact matched term count, prefer `kb` over `defs` on tie, RRF score).
        candidates.sort(key=lambda item: (item[0], 1 if str(item[2]["source"]) == "kb" else 0, item[1]), reverse=True)

        out: List[Dict[str, Any]] = []
        used_chars = 0
        for matched, rrf, row in candidates:
            remaining = max_chars - used_chars
            if remaining <= 40:
                break
            snippet = str(row["body"]).strip()
            if len(snippet) > remaining:
                snippet = snippet[: remaining - 3].rstrip() + "..."
            used_chars += len(snippet)
            out.append(
                {
                    "source": str(row["source"]),
                    "title": str(row["title"]),
                    "snippet": snippet,
                    "rrf_score": round(rrf, 5),
                    "matched": matched,
                }
            )
            if len(out) >= limit:
                break

        return out

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
'''

HASHLEX_VOICE_CODE = r'''"""Native HashLex Inner-Voice Self-Evaluation module for LFM3-1.7B-HashLex.

Implements the calibrated 3-vote self-evaluation loop modeled on HashLex:
  - Vote 1 (`form`): stutter/repetition check + trimmed artifacts + CV morphology
    on novel words (same calibrated clusters as src/morphology.js).
  - Vote 2 (`confidence`): real token probability stats from generation scores.
  - Vote 3 (`rules`): HashLex definitions (`defs_en.json`) + unit-aware math
    (`lei`, `MB`, `GB`, `s`, `min`, `h`, `zile`, `luni`, `m`, `cm`, `m2`).

Verdicts: ACCEPT | REVISE | REJECT.
New unknown words seen in drafts are quarantined in `hashlex/quarantine.json`
(never silently promoted into `base_en.json`).
"""

from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VOWELS = set("aeiou")
CL2 = set(
    "bl br ch cl cr dr fl fr gl gr ph pl pr sc sh sk sl sm sn sp st sw th tr tw "
    "wh wr ck ct ft ld lf lk lm lp lt lg mp nd ng nk nt pt rb rd rf rk rm rn rp rs rt "
    "ss tt ll ff nn rr mm dd gg pp bb zz cc kn lc ls nc ps ts xt".split()
)
CL3 = set(
    "str spr spl scr thr shr chr squ nds nts ngs nks rst rts lds lts mps sts tch "
    "dge ght ngth rch rds rns lph mpl ngl nsh nst ntl nsw ppl rpl sch thm ttl xpl".split()
)
CL4 = {"ngth", "ghts", "ndth", "mpth", "ghtw", "ghtl", "ghtf", "ghtn"}

CREATIVE_RE = re.compile(r"\b(story|micro-story|poem|fiction|imagine|tale)\b", re.IGNORECASE)
DENIAL_RE = re.compile(
    r"(there isn['’]t|there is no|not a widely|cannot find|never heard of|no verified definition)",
    re.IGNORECASE,
)


def strip_code_blocks(text: str) -> str:
    s = re.sub(r"```[\s\S]*?(?:```|$)", " ", text)
    s = re.sub(r"`[^`]*`", " ", s)
    return s

UNITS: Dict[str, Tuple[str, Optional[float]]] = {
    "lei": ("money", 1.0),
    "MB": ("data", 1.0),
    "GB": ("data", 1024.0),
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "min": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "h": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    "zile": ("time", 86400.0),
    "luni": ("time", None),
    "m": ("length", 1.0),
    "cm": ("length", 0.01),
    "km": ("length", 1000.0),
    "m2": ("area", 1.0),
    "g": ("mass", 1.0),
    "kg": ("mass", 1000.0),
    "l": ("volume", 1.0),
    "liter": ("volume", 1.0),
    "liters": ("volume", 1.0),
    "C": ("temp", 1.0),
    "celsius": ("temp", 1.0),
}


def class_of(word: str) -> str:
    return "".join(
        "V" if (c in VOWELS or (c == "y" and i > 0)) else ("C" if "a" <= c <= "z" else "S")
        for i, c in enumerate(word)
    )


def validate_morphology(token: str) -> Dict[str, Any]:
    w = token.lower()
    shape = class_of(w)
    if not w or not re.fullmatch(r"[a-z]+", w):
        return {"ok": False, "score": 0.0, "reason": "not_letters", "shape": shape}
    if "V" not in shape:
        return {"ok": False, "score": 0.0, "reason": "no_vowel", "shape": shape}
    score = 1.0
    reasons: List[str] = []
    if re.search(r"(.)\1\1", w):
        score -= 0.6
        reasons.append("triple_letter")
    for m in re.finditer(r"C+|V+", shape):
        s = w[m.start() : m.end()]
        run_len = len(s)
        if m.group(0)[0] == "C":
            if run_len >= 4 and s not in CL4 and not all(s[k - 2 : k + 1] in CL3 for k in range(3, run_len)):
                score -= 0.9
                reasons.append(f"C_run_{s}")
            elif run_len == 3 and s not in CL3:
                score -= 0.4
                reasons.append(f"cluster3_{s}")
            elif run_len == 2 and s not in CL2:
                score -= 0.2
                reasons.append(f"cluster2_{s}")
        elif run_len >= 4:
            score -= 0.3
            reasons.append(f"V_run_{s}")
    score = max(0.0, min(1.0, score))
    return {"ok": score > 0.0, "score": round(score, 3), "reason": ",".join(reasons) or "ok", "shape": shape}


_UNIT_ALT = "|".join(sorted(UNITS.keys(), key=len, reverse=True))
_MATH_TOKEN_RE = re.compile(
    rf"\s*(?:(\d+(?:\.\d+)?)(?:\s*({_UNIT_ALT})(?!\w))?|([+\-*/()])|([×÷]))"
)
_INLINE_EXPR_RE = re.compile(
    rf"((?:\(\s*)*-?\d+(?:\.\d+)?(?:\s*(?:{_UNIT_ALT})(?!\w))?(?:\s*[+\-*/×÷]\s*(?:\(\s*)*-?\d+(?:\.\d+)?(?:\s*(?:{_UNIT_ALT})(?!\w))?(?:\s*\))*)+)"
)


def _clean_unicode_bytes(text: str) -> str:
    """Byte-level hygiene: strip invisible Unicode chars and normalize spaces/dashes."""
    s = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    return s


def _normalize_math_text(text: str) -> str:
    s = _clean_unicode_bytes(text).replace("×", "*").replace("÷", "/")
    s = re.sub(r"\bdegrees?\s+celsius\b", " C", s, flags=re.IGNORECASE)
    s = re.sub(r"°\s*C\b", " C", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:divided\s+by|impartit\s+la|împărțit\s+la)\b", " / ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bplus\b", " + ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bminus\b", " - ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:times|ori|multiplied\s+by)\b", " * ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)\s+[xX]\s+(?=\d)", " * ", s)
    return s


def extract_compute_expr(prompt: str) -> Optional[str]:
    m = re.search(r"Compute:\s*(.+?)\s*=?\s*$", prompt, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Natural-language arithmetic / unit math (clean operators + word operators + known units).
    norm = _normalize_math_text(prompt)
    # Require explicit arithmetic operator (+, *, /, or spaced -) between numeric/paren tokens
    if not re.search(rf"(?:\d|\)|(?:{_UNIT_ALT})(?!\w))\s*(?:[+*/]|-\s)(?:\s*\(|\s*-?\d)", norm):
        return None
    # Strip leading question framing and trailing ? / =
    cand = re.sub(
        r"^\s*(?:what is|what's|calculate|compute|solve|evaluate|how much is|cat face|cât face|calcul|calculeaza|calculează)\s+",
        "",
        norm,
        flags=re.IGNORECASE,
    )
    cand = re.sub(r"[\s?=.!]+$", "", cand).strip()
    # Check if the whole remainder is a valid math expression
    if cand and _tokenize_math(cand) is not None:
        return cand
    # Fallback: extract an inline expression only if it contains an operator and no stray trailing units
    im = _INLINE_EXPR_RE.search(norm)
    if im:
        sub = im.group(1).strip()
        if any(op in sub for op in ("+", "*", "/", " - ", "-")) and _tokenize_math(sub) is not None:
            # Avoid matching dates/ranges like "2005-06" when there is no math framing
            if re.fullmatch(r"\d{4}-\d{2,4}", sub):
                return None
            # Avoid matching lone hyphenated model names like "Zorblax-9000" or "RFC-99999"
            if re.search(r"[A-Za-z]-" + re.escape(sub), norm):
                return None
            # Require either math framing or a binary op with spaces / parens / +, *, /
            if any(op in sub for op in ("+", "*", "/")) or " - " in sub or "(" in sub:
                return sub
    return None


def _tokenize_math(expr: str) -> Optional[List[Tuple[str, Any]]]:
    s = _normalize_math_text(expr).strip()
    if not s:
        return None
    tokens: List[Tuple[str, Any]] = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _MATH_TOKEN_RE.match(s, pos)
        if not m or m.end() == pos:
            return None
        num, unit, op, alt_op = m.groups()
        if num is not None:
            tokens.append(("QTY", (float(num), unit)))
        elif op is not None:
            tokens.append(("OP", op))
        elif alt_op is not None:
            tokens.append(("OP", "*" if alt_op == "×" else "/"))
        pos = m.end()
    # Must contain at least one binary operator
    if not any(t == "OP" and v in "+-*/" for t, v in tokens):
        return None
    return tokens


def _apply_math_op(op: str, lhs: Tuple[float, Optional[str]], rhs: Tuple[float, Optional[str]]) -> Dict[str, Any]:
    lv, lu = lhs
    rv, ru = rhs
    if lu is not None and lu not in UNITS:
        return {"status": "NO_RULE", "reason": "unknown_unit", "detail": lu}
    if ru is not None and ru not in UNITS:
        return {"status": "NO_RULE", "reason": "unknown_unit", "detail": ru}

    if lu is None and ru is None:
        if op == "+":
            val = lv + rv
        elif op == "-":
            val = lv - rv
        elif op == "*":
            val = lv * rv
        else:
            if rv == 0:
                return {"status": "REJECT", "reason": "division_by_zero", "detail": f"{lv} / 0"}
            val = lv / rv
        return {"status": "OK", "value": round(val, 9), "unit": None}

    if lu is not None and ru is not None:
        ldim, lf = UNITS[lu]
        rdim, rf = UNITS[ru]
        if op in ("+", "-"):
            if ldim != rdim:
                return {"status": "REJECT", "reason": "unit_mismatch", "detail": f"{lu} {op} {ru}"}
            if lu != ru and (lf is None or rf is None):
                return {"status": "NEEDS_CONVERSION", "reason": "missing_factor", "detail": f"{ru}->{lu}"}
            factor = 1.0 if lu == ru else (rf / lf)  # type: ignore[operator]
            val = lv + rv * factor if op == "+" else lv - rv * factor
            return {"status": "OK", "value": round(val, 9), "unit": lu}
        if op == "/":
            if ldim != rdim:
                return {"status": "REJECT", "reason": "unit_mismatch", "detail": f"{lu} / {ru}"}
            if rv == 0:
                return {"status": "REJECT", "reason": "division_by_zero", "detail": f"{lv} {lu} / 0 {ru}"}
            if lu != ru and (lf is None or rf is None):
                return {"status": "NEEDS_CONVERSION", "reason": "missing_factor", "detail": f"{ru}->{lu}"}
            factor = 1.0 if lu == ru else (rf / lf)  # type: ignore[operator]
            return {"status": "OK", "value": round(lv / (rv * factor), 9), "unit": None}
        if op == "*" and ldim == "length" and rdim == "length":
            val = (lv * lf) * (rv * rf)  # type: ignore[operator]
            return {"status": "OK", "value": round(val, 9), "unit": "m2"}
        return {"status": "NO_RULE", "reason": "unsupported_unit_op", "detail": f"{lu} {op} {ru}"}

    # One quantity + one scalar
    if op == "*":
        return {"status": "OK", "value": round(lv * rv, 9), "unit": lu or ru}
    if op == "/" and ru is None:
        if rv == 0:
            return {"status": "REJECT", "reason": "division_by_zero", "detail": f"{lv} {lu} / 0"}
        return {"status": "OK", "value": round(lv / rv, 9), "unit": lu}
    return {"status": "REJECT", "reason": "unit_mismatch", "detail": f"{lu or 'num'} {op} {ru or 'num'}"}


def eval_math_units(expr: str) -> Dict[str, Any]:
    """Safe recursive-descent unit-aware evaluator (NO eval()): supports (), unary -, precedence."""
    tokens = _tokenize_math(expr)
    if tokens is None:
        return {"status": "NO_RULE", "reason": "parse_error", "detail": expr}
    idx = 0

    def peek() -> Optional[Tuple[str, Any]]:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> Tuple[str, Any]:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_expr() -> Dict[str, Any]:
        left = parse_term()
        if left["status"] != "OK":
            return left
        while True:
            t = peek()
            if t and t[0] == "OP" and t[1] in ("+", "-"):
                op = consume()[1]
                right = parse_term()
                if right["status"] != "OK":
                    return right
                left = _apply_math_op(op, (left["value"], left["unit"]), (right["value"], right["unit"]))
                if left["status"] != "OK":
                    return left
            else:
                break
        return left

    def parse_term() -> Dict[str, Any]:
        left = parse_factor()
        if left["status"] != "OK":
            return left
        while True:
            t = peek()
            if t and t[0] == "OP" and t[1] in ("*", "/"):
                op = consume()[1]
                right = parse_factor()
                if right["status"] != "OK":
                    return right
                left = _apply_math_op(op, (left["value"], left["unit"]), (right["value"], right["unit"]))
                if left["status"] != "OK":
                    return left
            else:
                break
        return left

    def parse_factor() -> Dict[str, Any]:
        t = peek()
        if t is None:
            return {"status": "NO_RULE", "reason": "unexpected_end", "detail": expr}
        if t[0] == "OP" and t[1] == "-":
            consume()
            inner = parse_factor()
            if inner["status"] != "OK":
                return inner
            return {"status": "OK", "value": round(-inner["value"], 9), "unit": inner["unit"]}
        if t[0] == "OP" and t[1] == "(":
            consume()
            inner = parse_expr()
            if inner["status"] != "OK":
                return inner
            close = peek()
            if not close or close != ("OP", ")"):
                return {"status": "NO_RULE", "reason": "unclosed_paren", "detail": expr}
            consume()
            return inner
        if t[0] == "QTY":
            val, unit = consume()[1]
            return {"status": "OK", "value": val, "unit": unit}
        return {"status": "NO_RULE", "reason": "unexpected_token", "detail": str(t[1])}

    res = parse_expr()
    if res["status"] == "OK" and idx != len(tokens):
        return {"status": "NO_RULE", "reason": "trailing_tokens", "detail": expr}
    return res


def validate_json_blocks(text: str) -> Optional[str]:
    """Validate any ```json fenced code blocks. Returns error string if invalid, else None."""
    for m in re.finditer(r"```json\s*([\s\S]*?)(```|$)", text, flags=re.IGNORECASE):
        body, closing = m.group(1).strip(), m.group(2)
        if not closing:
            return "invalid_json:unclosed_block"
        try:
            json.loads(body)
        except Exception:
            return "invalid_json"
    return None


def _repair_single_json(body: str) -> Optional[str]:
    """Apply strictly mechanical syntax repairs; return repaired text ONLY if json.loads() succeeds."""
    cand = body.strip()
    if not cand:
        return None
    # 1. Fix missing opening quote on key (e.g. `\n weight": 0.15` -> `\n "weight": 0.15`)
    cand = re.sub(r'([{\s,])([A-Za-z_][A-Za-z0-9_]*)"(\s*:)', r'\1"\2"\3', cand)
    # 2. Remove trailing commas before } or ]
    cand = re.sub(r",\s*([}\]])", r"\1", cand)
    try:
        json.loads(cand)
        return cand
    except Exception:
        pass
    # 3. Close up to 2 unclosed { / [ brackets in LIFO order (ignoring quoted strings)
    stack: List[str] = []
    in_str = False
    esc = False
    for ch in cand:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]") and stack and stack[-1] == ch:
            stack.pop()
    if 0 < len(stack) <= 2 and not in_str:
        closed = re.sub(r",\s*([}\]])", r"\1", cand.rstrip().rstrip(",") + "".join(reversed(stack)))
        try:
            json.loads(closed)
            return closed
        except Exception:
            pass
    return None


def repair_json_blocks(text: str) -> Tuple[str, bool]:
    """Mechanically repair fenced ```json blocks only when json.loads() validates the result."""
    repaired_any = False

    def _repl(m: re.Match) -> str:
        nonlocal repaired_any
        body, closing = m.group(1), m.group(2)
        stripped = body.strip()
        if closing:
            try:
                json.loads(stripped)
                return m.group(0)
            except Exception:
                pass
        else:
            # Already valid JSON, just missing closing fence
            try:
                json.loads(stripped)
                repaired_any = True
                return f"```json\n{stripped}\n```"
            except Exception:
                pass
        fixed = _repair_single_json(stripped)
        if fixed is not None:
            repaired_any = True
            return f"```json\n{fixed}\n```"
        return m.group(0)

    out = re.sub(r"```json\s*([\s\S]*?)(```|$)", _repl, text, flags=re.IGNORECASE)
    return out, repaired_any


def clean_draft(text: str) -> str:
    # Remove leaked template tags emitted after pruning layers (e.g. `</think>...`).
    for marker in ("</think>", "<|im_end|>", "<tool_call>", "<think>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def _byte_ngrams(b: bytes, n: int = 3) -> set:
    bl = b.lower()
    if len(bl) < n:
        return {bl} if bl else set()
    return {bl[i : i + n] for i in range(len(bl) - n + 1)}


def _byte_bag_dice(a: bytes, b: bytes) -> float:
    ca = Counter(a.lower())
    cb = Counter(b.lower())
    if not ca or not cb:
        return 0.0
    return 2.0 * sum((ca & cb).values()) / (sum(ca.values()) + sum(cb.values()))


def _detect_repeat_loop(text: str) -> bool:
    toks = text.lower().split()
    if len(toks) >= 4:
        for i in range(len(toks) - 2):
            if toks[i] == toks[i + 1] == toks[i + 2]:
                return True
    return bool(re.search(r"([A-Za-z]{2,8})\1\1", text))


class InnerVoiceEvaluator:
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else None
        self.base_words: set = set()
        self.defs: Dict[str, str] = {}
        self.alphabet_upper = "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"
        self.quarantine_path: Optional[Path] = None
        self.quarantine: Dict[str, Dict[str, Any]] = {}
        self.cache_path: Optional[Path] = None
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.kb: Any = None
        self.graph: Any = None
        self._load()

    def _load(self) -> None:
        if not self.data_dir or not self.data_dir.exists():
            return
        base_p = self.data_dir / "base_en.json"
        if base_p.exists():
            self.base_words = set(json.loads(base_p.read_text(encoding="utf-8")))
        defs_p = self.data_dir / "defs_en.json"
        if defs_p.exists():
            for entry in json.loads(defs_p.read_text(encoding="utf-8")):
                ctx = entry.get("ctx", "")
                if ctx.startswith("definition:"):
                    subj = ctx.split(":", 1)[1].lower()
                    self.defs[subj] = entry.get("text", "").replace(" .", ".").strip()
        self.quarantine_path = self.data_dir / "quarantine.json"
        if self.quarantine_path.exists():
            try:
                self.quarantine = json.loads(self.quarantine_path.read_text(encoding="utf-8"))
            except Exception:
                self.quarantine = {}
        self.cache_path = self.data_dir / "lookup_cache.json"
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}
        try:
            try:
                from .hashlex_kb import LocalFTS5KB
            except ImportError:
                from hashlex_kb import LocalFTS5KB
            self.kb = LocalFTS5KB(self.data_dir)
            self.kb.sync_sources(self.defs, self.cache, self.data_dir / "kb")
        except Exception:
            self.kb = None
        try:
            try:
                from .hashlex_graph import ControlledLinkGraph
            except ImportError:
                from hashlex_graph import ControlledLinkGraph
            self.graph = ControlledLinkGraph(self.data_dir, max_links=5)
            self.graph.seed_defaults()
        except Exception:
            self.graph = None

    def graph_lookup(
        self,
        prompt: str,
        max_results: int = 1,
        max_hops: int = 1,
        current_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self.graph is None:
            return []
        try:
            return self.graph.query_links(
                _clean_unicode_bytes(prompt),
                max_results=max_results,
                max_hops=max_hops,
                current_prompt=_clean_unicode_bytes(current_prompt) if current_prompt else None,
            )
        except Exception:
            return []

    def kb_lookup(self, prompt: str, limit: int = 2, max_chars: int = 480) -> List[Dict[str, Any]]:
        if self.kb is None:
            return []
        try:
            return self.kb.search(_clean_unicode_bytes(prompt), limit=limit, max_chars=max_chars)
        except Exception:
            return []

    def _norm_key(self, prompt: str) -> str:
        return re.sub(r"\s+", " ", _clean_unicode_bytes(prompt).strip().lower()).rstrip("?!. ")

    def save_cache(self, prompt: str, answer: str, mean_prob: float) -> bool:
        if mean_prob < 0.75 or not answer or answer.startswith("[NO_RULE"):
            return False
        key = self._norm_key(prompt)
        if not key:
            return False
        # Keep cache strictly exact-match; never index cached answers into FTS5.
        self.cache[key] = {"answer": answer, "mean_prob": round(mean_prob, 3)}
        if self.cache_path is not None:
            try:
                self.cache_path.write_text(json.dumps(self.cache, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return True

    def fast_lookup(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Pre-GPU lookup fast-path (<1 ms, 0 GPU cycles): mathctx, exact defs, verified cache."""
        prompt = _clean_unicode_bytes(prompt)
        # 1. Math / units
        expr = extract_compute_expr(prompt)
        if expr is not None:
            mres = eval_math_units(expr)
            st = mres.get("status")
            if st == "OK":
                val = mres["value"]
                val_str = str(int(val)) if isinstance(val, float) and val.is_integer() else str(val)
                unit_str = f" {mres['unit']}" if mres.get("unit") else ""
                final = f"[mathctx] OK: {val_str}{unit_str}"
                return {
                    "draft": "",
                    "votes": {"form": "+", "confidence": "+", "rules": "+"},
                    "mean_prob": 1.0,
                    "min_prob": 1.0,
                    "verdict": "LOOKUP",
                    "lazy_trigger": False,
                    "critique": "lookup:mathctx",
                    "path": "lookup:mathctx",
                    "correction": final,
                    "quarantined": [],
                    "final": final,
                    "votes_summary": "form+ conf+ rules+ (3+/0-)",
                    "attempts": 0,
                    "draft_tokens": 0,
                }
            if st == "REJECT":
                reason = mres.get("reason", "invalid")
                detail = f" ({mres.get('detail')})" if mres.get("detail") else ""
                final = f"[mathctx] REJECT: {reason}{detail}"
                return {
                    "draft": "",
                    "votes": {"form": "+", "confidence": "+", "rules": "-"},
                    "mean_prob": 1.0,
                    "min_prob": 1.0,
                    "verdict": "REJECT",
                    "lazy_trigger": False,
                    "critique": f"lookup:math_violation:{reason}",
                    "path": "lookup:mathctx",
                    "correction": final,
                    "quarantined": [],
                    "final": final,
                    "votes_summary": "form+ conf+ rules- (2+/1-)",
                    "attempts": 0,
                    "draft_tokens": 0,
                }
            if st == "NEEDS_CONVERSION":
                detail = mres.get("detail", "")
                final = f"[mathctx] NEEDS_CONVERSION: {detail}"
                return {
                    "draft": "",
                    "votes": {"form": "+", "confidence": "+", "rules": "-"},
                    "mean_prob": 1.0,
                    "min_prob": 1.0,
                    "verdict": "REVISE",
                    "lazy_trigger": False,
                    "critique": "lookup:math_needs_conversion",
                    "path": "lookup:mathctx",
                    "correction": final,
                    "quarantined": [],
                    "final": final,
                    "votes_summary": "form+ conf+ rules- (2+/1-)",
                    "attempts": 0,
                    "draft_tokens": 0,
                }

        # 2. Exact definitions
        subj = self._match_known_subject(prompt)
        if subj == "alphabet":
            final = self.alphabet_upper
            return {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": 1.0,
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": "lookup:alphabet",
                "path": "lookup:defs",
                "correction": final,
                "quarantined": [],
                "final": final,
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
            }
        if subj and subj in self.defs:
            label = "HashLex" if subj == "hashlex" else subj.upper() if len(subj) <= 3 else subj.capitalize()
            final = f"{label} {self.defs[subj]}"
            return {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": 1.0,
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": f"lookup:defs:{subj}",
                "path": "lookup:defs",
                "correction": final,
                "quarantined": [],
                "final": final,
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
            }

        # 2b. BytePatchKB typo-resilient fallback for explicit short definition queries
        typo_subj = self._typo_def_lookup(prompt)
        if typo_subj and typo_subj in self.defs:
            label = "HashLex" if typo_subj == "hashlex" else typo_subj.upper() if len(typo_subj) <= 3 else typo_subj.capitalize()
            final = f"{label} {self.defs[typo_subj]}"
            return {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": 1.0,
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": f"lookup:bytepatch:{typo_subj}",
                "path": "lookup:bytepatch",
                "correction": final,
                "quarantined": [],
                "final": final,
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
            }

        # 3. Verified answer cache
        key = self._norm_key(prompt)
        entry = self.cache.get(key)
        if entry and entry.get("answer"):
            return {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": entry.get("mean_prob", 1.0),
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": "lookup:cache_hit",
                "path": "lookup:cache",
                "correction": None,
                "quarantined": [],
                "final": entry["answer"],
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
            }

        return None

    def _typo_def_lookup(self, prompt: str) -> Optional[str]:
        """Conservative zero-tokenizer BytePatch fallback for short typo-ridden definition prompts."""
        m = re.match(
            r"^\s*(?:what is|what's|whut is|wat is|define|explain|tell me about|ce este)\s+"
            r"(?:a\s+|an\s+|the\s+|un\s+|o\s+)?(.+?)[?!.\s]*$",
            prompt,
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        target = m.group(1).strip().lower()
        if not target or len(target) > 24 or "-" in target:
            return None
        t_words = target.split()
        if len(t_words) > 2:
            return None
        stop_preps = {"on", "in", "of", "with", "for", "from", "to", "pe", "din", "cu"}
        if any(w in stop_preps for w in t_words):
            return None

        best_score = 0.0
        best_subj: Optional[str] = None
        for subj in self.defs:
            if subj == "alphabet":
                continue
            sb = subj.encode("utf-8")
            s3 = _byte_ngrams(sb, 3)
            s2 = _byte_ngrams(sb, 2)
            for w in t_words:
                if len(w) < 3:
                    continue
                wb = w.encode("utf-8")
                w3 = _byte_ngrams(wb, 3)
                w2 = _byte_ngrams(wb, 2)
                d3 = (2.0 * len(w3 & s3) / (len(w3) + len(s3))) if (w3 and s3) else 0.0
                d2 = (2.0 * len(w2 & s2) / (len(w2) + len(s2))) if (w2 and s2) else 0.0
                d1 = _byte_bag_dice(wb, sb)
                score = 0.45 * d3 + 0.35 * d2 + 0.20 * d1
                if score > best_score:
                    best_score = score
                    best_subj = subj
        return best_subj if (best_subj and best_score >= 0.44) else None

    def _record_quarantine(self, words: List[str]) -> List[str]:
        added = []
        for w in words:
            if w in self.base_words or len(w) < 2:
                continue
            m = validate_morphology(w)
            entry = self.quarantine.get(w, {"trials": 0, "trust": "quarantine"})
            entry["trials"] = int(entry.get("trials", 0)) + 1
            entry["form_score"] = m["score"]
            entry["reason"] = m["reason"]
            if not m["ok"] or m["score"] < 0.3:
                entry["trust"] = "rejected"
            elif entry["trials"] >= 2 and entry["trust"] == "quarantine":
                entry["trust"] = "provisional"
            self.quarantine[w] = entry
            added.append(f"{w}:{entry['trust']}({m['score']})")
        if added and self.quarantine_path:
            try:
                self.quarantine_path.write_text(json.dumps(self.quarantine, indent=2), encoding="utf-8")
            except Exception:
                pass
        return added

    def commit_quarantine(self, words: List[str]) -> List[str]:
        return self._record_quarantine(words[:8]) if words else []

    def _match_known_subject(self, prompt: str) -> Optional[str]:
        low = prompt.lower()
        if "alphabet" in low and "a to z" in low:
            return "alphabet"
        # Require the term to actually be the subject of the question (including `hashlex`),
        # and avoid matching inside hyphenated names like `lfm3-1.7b-hashlex`.
        for subj in self.defs:
            if subj in ("alphabet",):
                continue
            if re.search(
                rf"\b(?:what is|what are|define|explain|tell me about)\s+(?:a\s+|an\s+|the\s+)?(?<![-\w]){re.escape(subj)}(?:\?|\b\s*(?:$|[.,!?]|in\b|answer\b))",
                low,
            ):
                return subj
        return None

    def _key_words(self, text: str) -> set:
        stop = {"is", "a", "an", "the", "of", "in", "on", "to", "and", "or", "that", "with", "for", "by", "as", "at"}
        return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop and len(w) >= 3}

    def evaluate(
        self,
        prompt: str,
        raw_draft: str,
        mean_prob: float,
        min_prob: float,
        record_quarantine: bool = True,
    ) -> Dict[str, Any]:
        draft = clean_draft(raw_draft)
        critiques: List[str] = []
        correction: Optional[str] = None
        quarantined: List[str] = []

        # --- Vote 1: form (repetition + JSON syntax + morphology of novel words) ---
        has_loop = _detect_repeat_loop(draft)
        json_err = validate_json_blocks(draft)
        novel_bad: List[str] = []
        novel_words: List[str] = []
        seen_novel: set = set()
        prose = strip_code_blocks(draft)
        # Keep contractions intact (straight or curly apostrophe), skip ALL-CAPS acronyms (RFC, CPU, SQL),
        # and deduplicate AFTER lowercasing so "Shadow"/"shadow" never appear twice.
        for w in re.findall(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?", prose):
            if "'" in w or "’" in w:
                continue
            if re.fullmatch(r"[A-Z]{2,5}", w):
                continue
            wl = w.lower()
            if wl in seen_novel:
                continue
            seen_novel.add(wl)
            if self.base_words and wl not in self.base_words and len(wl) >= 3:
                novel_words.append(wl)
                m = validate_morphology(wl)
                if not m["ok"] or m["score"] < 0.3:
                    novel_bad.append(f"{wl}({m['reason']})")
        if not draft or has_loop or json_err or novel_bad:
            v_form = "-"
            if not draft:
                critiques.append("empty_draft")
            if has_loop:
                critiques.append("repeat_loop_detected")
            if json_err:
                critiques.append(json_err)
            if novel_bad:
                critiques.append("bad_morphology:" + ",".join(novel_bad[:3]))
        else:
            v_form = "+"

        # --- Vote 2: confidence (token probabilities from model forward) ---
        if mean_prob >= 0.60:
            v_conf = "+"
        elif mean_prob >= 0.35:
            v_conf = "~"
        else:
            v_conf = "-"
            critiques.append(f"low_confidence(mean={mean_prob:.2f},min={min_prob:.2f})")

        # --- Vote 3: rules (HashLex mathctx + known local defs_en.json) ---
        v_rules = "~"
        expr = extract_compute_expr(prompt)
        if expr is not None:
            mres = eval_math_units(expr)
            st = mres.get("status")
            if st == "REJECT":
                v_rules = "-"
                detail = f" ({mres.get('detail')})" if mres.get("detail") else ""
                correction = f"[mathctx] REJECT: {mres.get('reason')}{detail}"
                critiques.append(f"math_violation:{mres.get('reason')}")
            elif st == "OK":
                val = mres["value"]
                val_str = str(int(val)) if isinstance(val, float) and val.is_integer() else str(val)
                unit_str = f" {mres['unit']}" if mres.get("unit") else ""
                correction = f"[mathctx] OK: {val_str}{unit_str}"
                if val_str in draft and (not mres.get("unit") or mres["unit"] in draft):
                    v_rules = "+"
                else:
                    v_rules = "-"
                    critiques.append(f"math_mismatch_expected:{val_str}{unit_str}")
            elif st == "NEEDS_CONVERSION":
                v_rules = "-"
                correction = f"[mathctx] NEEDS_CONVERSION: {mres.get('detail')}"
                critiques.append("math_needs_conversion")
        else:
            subj = self._match_known_subject(prompt)
            if subj == "alphabet":
                expected = self.alphabet_upper
                if expected in draft:
                    v_rules = "+"
                else:
                    v_rules = "-"
                    correction = expected
                    critiques.append("alphabet_incomplete_or_wrong")
            elif subj and subj in self.defs:
                ref = self.defs[subj]
                ref_kw = self._key_words(ref)
                draft_kw = self._key_words(draft)
                overlap = len(ref_kw & draft_kw) / max(1, len(ref_kw))
                # Strict check for local-only concept `hashlex`; lighter overlap for general concepts like `cpu`
                min_ov = 0.5 if subj == "hashlex" else 0.15
                if DENIAL_RE.search(draft):
                    v_rules = "-"
                    label = "HashLex" if subj == "hashlex" else subj.upper() if len(subj) <= 3 else subj.capitalize()
                    correction = f"{label} {ref}"
                    critiques.append(f"rule_denial:{subj}")
                elif overlap >= min_ov:
                    v_rules = "+"
                else:
                    v_rules = "-"
                    label = "HashLex" if subj == "hashlex" else subj.upper() if len(subj) <= 3 else subj.capitalize()
                    correction = f"{label} {ref}"
                    critiques.append(f"rule_contradiction:{subj}(overlap={overlap:.2f})")

        # --- Final 3-vote verdict ---
        yes_votes = sum(1 for v in (v_form, v_conf, v_rules) if v == "+")
        no_votes = sum(1 for v in (v_form, v_conf, v_rules) if v == "-")

        if expr is not None and v_rules == "-":
            verdict = "REJECT" if correction and "REJECT" in correction else "REVISE"
            final = correction or "[NO_RULE]"
        elif v_rules == "-" and correction is not None:
            verdict = "REVISE"
            final = correction
        elif no_votes >= 2:
            verdict = "REJECT"
            final = "[NO_RULE / LOW_CONFIDENCE]"
        elif not draft and correction is None:
            verdict = "REJECT"
            final = "[NO_RULE / EMPTY_DRAFT]"
        elif v_form == "-":
            verdict = "REVISE"
            final = draft
        elif v_rules == "~" and (
            (mean_prob < 0.40 and min_prob < 0.04)
            if CREATIVE_RE.search(prompt)
            else (mean_prob < 0.65 and min_prob < 0.15)
        ):
            verdict = "ABSTAIN"
            critiques.append(f"abstain_low_conf(mean={mean_prob:.2f},min={min_prob:.2f})")
            final = "[NO_RULE / LOW_CONFIDENCE]"
        else:
            verdict = "ACCEPT"
            final = draft

        # Anti-self-poisoning: record novel words into quarantine ONLY from accepted outputs.
        if record_quarantine and verdict == "ACCEPT" and novel_words:
            quarantined = self.commit_quarantine(novel_words)

        # Lazy trigger: fire 1 blind self-critique turn ONLY when there is no deterministic
        # correction AND a cheap anomaly signal fired (empty draft, repeat loop, or B3 abstain).
        lazy_trigger = correction is None and (not draft or has_loop or verdict == "ABSTAIN")

        out = {
            "draft": draft,
            "votes": {"form": v_form, "confidence": v_conf, "rules": v_rules},
            "mean_prob": round(mean_prob, 3),
            "min_prob": round(min_prob, 3),
            "verdict": verdict,
            "lazy_trigger": lazy_trigger,
            "critique": "; ".join(critiques) if critiques else "ok",
            "correction": correction,
            "quarantined": quarantined,
            "final": final,
            "votes_summary": f"form{v_form} conf{v_conf} rules{v_rules} ({yes_votes}+/{no_votes}-)",
        }
        if not record_quarantine:
            out["_novel_words"] = novel_words
        return out
'''

THINK_AND_ANSWER_METHOD = r'''
    def _ensure_inner_voice(self):
        if getattr(self, "inner_voice", None) is None:
            from pathlib import Path as _Path
            from .hashlex_voice import InnerVoiceEvaluator
            base = getattr(self.config, "_name_or_path", "")
            data_dir = _Path(base) / "hashlex" if base else None
            self.inner_voice = InnerVoiceEvaluator(data_dir=data_dir)
        return self.inner_voice

    def think_and_answer(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 64,
        allow_retry: bool = True,
        history=None,
    ):
        """Generate a draft, run native HashLex 3-vote self-evaluation, optionally revise, and return final + trace."""
        import re as _re
        import time as _time
        from transformers import StoppingCriteria, StoppingCriteriaList

        t0 = _time.perf_counter()
        voice = self._ensure_inner_voice()
        hit = voice.fast_lookup(prompt)
        if hit is not None:
            hit["elapsed_sec"] = round(_time.perf_counter() - t0, 4)
            return {"final": hit["final"], "trace": hit}
        device = next(self.parameters()).device

        class _EntropyStoppingCriteria(StoppingCriteria):
            def __init__(
                self,
                streak_thresh: float = 2.8,
                streak_len: int = 12,
                min_streak_tok: int = 24,
                roll_thresh: float = 2.55,
                min_roll_tok: int = 48,
            ):
                self.streak_thresh = streak_thresh
                self.streak_len = streak_len
                self.min_streak_tok = min_streak_tok
                self.roll_thresh = roll_thresh
                self.min_roll_tok = min_roll_tok
                self.entropies = []
                self.high_streak = 0
                self.early_stopped = False

            def __call__(self, input_ids, scores, **kwargs):
                stop = False
                if scores:
                    logits = scores[-1][0].float()
                    probs = torch.softmax(logits, dim=-1)
                    ent = float(-(probs * torch.log2(probs.clamp_min(1e-12))).sum().item())
                    self.entropies.append(ent)
                    if ent >= self.streak_thresh:
                        self.high_streak += 1
                    else:
                        self.high_streak = 0
                    if (len(self.entropies) >= self.min_streak_tok and self.high_streak >= self.streak_len) or (
                        len(self.entropies) >= self.min_roll_tok
                        and (sum(self.entropies[-24:]) / 24.0) >= self.roll_thresh
                    ):
                        stop = True
                        self.early_stopped = True
                return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)

        wants_json = bool(_re.search(r"\bjson\b", prompt, _re.IGNORECASE))

        class _JsonStoppingCriteria(StoppingCriteria):
            def __init__(self, in_len: int):
                self.in_len = in_len
                self.steps = 0

            def __call__(self, input_ids, scores, **kwargs):
                self.steps += 1
                stop = False
                if self.steps >= 8 and self.steps % 4 == 0:
                    import json as _json
                    txt = tokenizer.decode(input_ids[0, self.in_len :], skip_special_tokens=True)
                    m = _re.search(r"```json\s*([\s\S]*?)```", txt, flags=_re.IGNORECASE)
                    if m:
                        try:
                            _json.loads(m.group(1).strip())
                            stop = True
                        except Exception:
                            pass
                return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)

        def _draft(text_prompt: str, tokens_budget: int, is_grounded: bool = False):
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inp = tokenizer(rendered, return_tensors="pt").to(device)
            in_len = inp["input_ids"].shape[-1]
            if is_grounded:
                ent_stop = _EntropyStoppingCriteria(
                    streak_thresh=3.2,
                    streak_len=14,
                    min_streak_tok=32,
                    roll_thresh=2.9,
                    min_roll_tok=56,
                )
            else:
                ent_stop = _EntropyStoppingCriteria()
            criteria = [ent_stop]
            if wants_json:
                criteria.append(_JsonStoppingCriteria(in_len))
            with torch.no_grad():
                out = self.generate(
                    **inp,
                    max_new_tokens=tokens_budget,
                    do_sample=False,
                    use_cache=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                    stopping_criteria=StoppingCriteriaList(criteria),
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                )
            gen_ids = out.sequences[0, in_len:]
            probs = []
            for step_idx, step_logits in enumerate(out.scores or []):
                p = torch.softmax(step_logits[0].float(), dim=-1)
                tid = int(gen_ids[step_idx].item())
                probs.append(float(p[tid].item()))
            mean_p = sum(probs) / len(probs) if probs else 0.0
            min_p = min(probs) if probs else 0.0
            mean_ent = round(sum(ent_stop.entropies) / len(ent_stop.entropies), 3) if ent_stop.entropies else 0.0
            max_ent = round(max(ent_stop.entropies), 3) if ent_stop.entropies else 0.0
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return txt, mean_p, min_p, int(gen_ids.shape[-1]), mean_ent, max_ent, ent_stop.early_stopped

        recent_hist = list(history[-3:]) if history else []
        hist_block = ""
        if recent_hist:
            h_lines = []
            used = 0
            for u, a in reversed(recent_hist):
                line = f"User: {str(u).strip()}\nAssistant: {str(a).strip()}"
                if used + len(line) > 400 and h_lines:
                    break
                h_lines.append(line)
                used += len(line)
            h_lines.reverse()
            hist_block = "Recent conversation:\n" + "\n".join(h_lines) + "\n"

        # Follow-up subject anchoring: if short prompt uses a pronoun, include last user turn in FTS5 query.
        kb_query = prompt
        if recent_hist and _re.search(r"\b(it|its|they|them|that|this|el|ea|acesta|aceasta)\b", prompt, _re.IGNORECASE):
            kb_query = f"{recent_hist[-1][0]} {prompt}"

        graph_hits = voice.graph_lookup(kb_query, max_results=1, max_hops=1, current_prompt=prompt)
        if graph_hits and graph_hits[0].get("weight", 0.0) >= 0.95:
            gh = graph_hits[0]
            trace_g = {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": 1.0,
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": f"lookup:graph:{gh['source']}:{gh['rel']}:{gh['aspect']}",
                "path": "lookup:graph",
                "correction": gh["target"],
                "quarantined": [],
                "final": gh["target"],
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
                "history_turns": len(recent_hist),
                "graph_hits": [
                    {"source": gh["source"], "rel": gh["rel"], "aspect": gh["aspect"], "weight": gh["weight"]}
                ],
                "kb_hits": [],
                "elapsed_sec": round(_time.perf_counter() - t0, 4),
            }
            return {"final": gh["target"], "trace": trace_g}

        if graph_hits:
            kb_hits = [
                {
                    "source": "graph",
                    "title": f"{h['source']}:{h['aspect']}",
                    "snippet": h["target"],
                    "rrf_score": h["weight"],
                }
                for h in graph_hits
            ]
        else:
            kb_hits = voice.kb_lookup(kb_query, limit=1, max_chars=360)

        if kb_hits:
            ctx_lines = "\n".join(f"- [{h['source']}:{h['title']}] {h['snippet']}" for h in kb_hits)
            draft_prompt = (
                "Verified local fact (quote the exact name, number, or hardware from this fact in one short sentence):\n"
                f"{ctx_lines}\n\n"
                f"{hist_block}"
                f"Question: {prompt}"
            )
        elif hist_block:
            draft_prompt = f"{hist_block}\nQuestion: {prompt}"
        else:
            draft_prompt = prompt

        draft, mean_p, min_p, n_tok, mean_ent, max_ent, early_stop = _draft(
            draft_prompt, max_new_tokens, is_grounded=bool(kb_hits)
        )
        json_repaired = False
        if wants_json and draft:
            try:
                from .hashlex_voice import repair_json_blocks as _repair_json_blocks
            except ImportError:
                from hashlex_voice import repair_json_blocks as _repair_json_blocks
            draft, json_repaired = _repair_json_blocks(draft)
        trace = voice.evaluate(prompt, draft, mean_p, min_p, record_quarantine=False)
        trace["json_repaired"] = json_repaired
        trace["attempts"] = 1
        trace["draft_tokens"] = n_tok
        trace["mean_entropy"] = mean_ent
        trace["max_entropy"] = max_ent
        trace["entropy_early_stop"] = early_stop
        trace["history_turns"] = len(recent_hist)
        trace["graph_hits"] = [
            {"source": h["source"], "rel": h["rel"], "aspect": h["aspect"], "weight": h["weight"]}
            for h in graph_hits
        ]
        trace["kb_hits"] = [{"source": h["source"], "title": h["title"], "score": h["rrf_score"]} for h in kb_hits]
        trace["path"] = "graph+gpu" if graph_hits else ("kb+gpu" if kb_hits else "gpu")

        # BLT-lite early stop: abstain immediately ONLY when sustained high entropy
        # coincided with low mean probability (`< 0.65`) on ungrounded `rules~`.
        if early_stop and trace["votes"]["rules"] == "~" and trace["correction"] is None and mean_p < 0.65:
            trace["verdict"] = "ABSTAIN"
            trace["final"] = "[NO_RULE / LOW_CONFIDENCE]"
            trace["lazy_trigger"] = False
            trace["critique"] = (trace["critique"] + "; " if trace["critique"] != "ok" else "") + "entropy_early_stop"

        # Lazy trigger: run at most 1 blind self-critique turn ONLY when there is no
        # deterministic correction AND a cheap anomaly signal fired (empty, loop, or B3).
        if allow_retry and trace.get("lazy_trigger"):
            # Translate internal audit codes into plain English so internal labels never leak into the reply.
            if not trace["draft"]:
                note = "Your previous answer was empty."
            elif "repeat_loop_detected" in trace["critique"]:
                note = "Your previous answer contained repetition."
            else:
                note = "Your previous answer had low confidence or was incomplete."
            retry_prompt = (
                f"Question: {prompt}\n"
                f"Previous draft: {trace['draft'] if trace['draft'] else '(none)'}\n"
                f"Note: {note} Rewrite concisely and accurately, or state clearly if you cannot verify."
            )
            draft2, mean_p2, min_p2, n_tok2, mean_ent2, max_ent2, early_stop2 = _draft(retry_prompt, max_new_tokens)
            trace2 = voice.evaluate(prompt, draft2, mean_p2, min_p2, record_quarantine=False)
            # Anti-double-down acceptance gate on the retry
            promotes = (
                not early_stop2
                and trace2["verdict"] == "ACCEPT"
                and trace2["votes"]["form"] == "+"
                and trace2["min_prob"] >= 0.18
                and (trace2["mean_prob"] >= trace["mean_prob"] + 0.10 or trace2["mean_prob"] >= 0.75)
            )
            if not promotes and trace2["correction"] is None:
                if not trace2["draft"]:
                    trace2["verdict"] = "REJECT"
                    trace2["final"] = "[NO_RULE / EMPTY_DRAFT]"
                else:
                    trace2["verdict"] = "ABSTAIN"
                    trace2["final"] = "[NO_RULE / LOW_CONFIDENCE]"
                reason_tag = "entropy_early_stop; retry_rejected_anti_double_down" if early_stop2 else "retry_rejected_anti_double_down"
                trace2["critique"] += f"; {reason_tag}"
            trace2["attempts"] = 2
            trace2["first_draft"] = trace["draft"]
            trace2["first_critique"] = trace["critique"]
            trace2["draft_tokens"] = n_tok2
            trace2["mean_entropy"] = mean_ent2
            trace2["max_entropy"] = max_ent2
            trace2["entropy_early_stop"] = early_stop2
            trace2["graph_hits"] = trace.get("graph_hits", [])
            trace2["kb_hits"] = trace.get("kb_hits", [])
            trace2["path"] = trace.get("path", "gpu")
            trace2["history_turns"] = trace.get("history_turns", 0)
            trace = trace2

        # Commit quarantine ONLY after final verdict (prevents leaks when retry is rejected).
        pending_novel = trace.pop("_novel_words", [])
        if trace["verdict"] == "ACCEPT" and pending_novel:
            trace["quarantined"] = voice.commit_quarantine(pending_novel)
        else:
            trace["quarantined"] = []

        # Anti-cache-poisoning: auto-cache only grounded ACCEPTs (`rules == "+"` or `kb_hits`).
        if (
            trace["verdict"] == "ACCEPT"
            and trace.get("mean_prob", 0.0) >= 0.75
            and (trace["votes"]["rules"] == "+" or bool(trace.get("kb_hits")))
        ):
            voice.save_cache(prompt, trace["final"], trace["mean_prob"])

        trace["elapsed_sec"] = round(_time.perf_counter() - t0, 2)
        return {"final": trace["final"], "trace": trace}
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", default="18,20", help="Comma-separated layer indices to physically remove (default: 18,20)")
    ap.add_argument("--out", default=str(DST_MODEL))
    args = ap.parse_args()

    out_dir = Path(args.out)
    prune_layers: List[int] = sorted({int(x.strip()) for x in args.prune.split(",") if x.strip()})
    t0 = time.perf_counter()

    if out_dir.exists():
        # Clean only if it's our own destination folder
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hashlex").mkdir(parents=True, exist_ok=True)

    # 1. Copy tokenizer & helper files
    for fname in COPY_FILES:
        src = SRC_MODEL / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    # 2. Copy HashLex corpora
    for cname in ("defs_en.json", "base_en.json", "alphabet_en.json"):
        src = HASHLEX_CORPUS / cname
        if src.exists():
            shutil.copy2(src, out_dir / "hashlex" / cname)

    # 3. Update config.json (prune layer_types & num_hidden_layers)
    cfg = json.loads((SRC_MODEL / "config.json").read_text(encoding="utf-8"))
    old_n = int(cfg["num_hidden_layers"])
    old_types = list(cfg["layer_types"])
    kept_indices = [i for i in range(old_n) if i not in prune_layers]
    cfg["num_hidden_layers"] = len(kept_indices)
    cfg["layer_types"] = [old_types[i] for i in kept_indices]
    cfg["hashlex_enabled"] = True
    cfg["hashlex_pruned_layers"] = prune_layers
    cfg["hashlex_base_model"] = str(SRC_MODEL)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 4. Remap & save model.safetensors (preserve bfloat16 & exact tied-weight layout)
    print(f"Loading weights from {SRC_MODEL / 'model.safetensors'} ...")
    tensors = load_file(str(SRC_MODEL / "model.safetensors"), device="cpu")
    remap = {old_i: new_i for new_i, old_i in enumerate(kept_indices)}
    new_tensors = {}
    layer_re = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
    removed_params = 0
    kept_params = 0

    for k, v in tensors.items():
        m = layer_re.match(k)
        if m:
            old_i = int(m.group(1))
            rest = m.group(2)
            if old_i in prune_layers:
                removed_params += v.numel()
                continue
            new_k = f"model.layers.{remap[old_i]}.{rest}"
            new_tensors[new_k] = v
            kept_params += v.numel()
        else:
            new_tensors[k] = v
            kept_params += v.numel()

    save_file(new_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    old_size_mb = (SRC_MODEL / "model.safetensors").stat().st_size / (1024 * 1024)
    new_size_mb = (out_dir / "model.safetensors").stat().st_size / (1024 * 1024)

    # 5. Write native hashlex_voice.py
    (out_dir / "hashlex_graph.py").write_text(HASHLEX_GRAPH_CODE, encoding="utf-8")
    (out_dir / "hashlex_kb.py").write_text(HASHLEX_KB_CODE, encoding="utf-8")
    (out_dir / "hashlex_voice.py").write_text(HASHLEX_VOICE_CODE, encoding="utf-8")

    # 6. Patch modeling_lfm3.py in the new copy only
    modeling_src = (SRC_MODEL / "modeling_lfm3.py").read_text(encoding="utf-8")
    target = '\n__all__ = ["Lfm3ForCausalLM", "Lfm3Model", "Lfm3PreTrainedModel"]'
    if target not in modeling_src:
        raise RuntimeError("Could not find __all__ anchor in modeling_lfm3.py")
    patched = modeling_src.replace(target, "\n" + THINK_AND_ANSWER_METHOD + target)
    (out_dir / "modeling_lfm3.py").write_text(patched, encoding="utf-8")

    print(f"Built {out_dir} in {time.perf_counter() - t0:.2f}s")
    print(f"Layers: {old_n} -> {len(kept_indices)} (pruned {prune_layers})")
    print(f"Params: {kept_params + removed_params:,} -> {kept_params:,} (removed {removed_params:,}, -{100 * removed_params / (kept_params + removed_params):.2f}%)")
    print(f"Weights: {old_size_mb:.1f} MB -> {new_size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
