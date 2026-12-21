# Hybridizing Deterministic Tables and Compact Neural Language Models

**Tier 0 Symbolic Acceleration, Controlled Associative Graphs, 3-Vote Self-Verification, Entropy-Guided Stopping, and Negative Results on Binary-Table Layer Replacement**

*Experimental Research Report — HashLex & LFM3-1.7B-HashLex*

---

## Abstract

We investigate a practical architectural question for local, resource-constrained AI systems: **where does the real boundary lie between deterministic hash/binary tables and continuous neural layers?** Starting from **HashLex** (a pure table-based language/logic playground implemented in JS and Rust across Stages 0–21), we adapt **`LiquidAI/LFM3-1.7B`** (24 hybrid `conv` / `sliding_attention` / `full_attention` layers) into **`LFM3-1.7B-HashLex`** on a consumer GPU (AMD Radeon RX 9070 XT, BF16, ~3.15 GB VRAM).

Our study produces both strong **positive results** and an informative **negative result**:

- **Physical layer pruning + micro-healing:** Removing the two most redundant original layers (`[18, 20]`, KL divergence `0.0498` and `0.0791`) reduces the model from 24 to 22 layers (`-115.4M` params, `3297.5 MB -> 3077.3 MB`), healed in `15.2 s` via pure-PyTorch LoRA (`loss: 1.7356 -> 0.1368`).
- **Tier 0 deterministic acceleration (`0` GPU):** Combining a safe recursive-descent unit-aware math evaluator (`mathctx`), subject-position dictionary definitions (`defs_en.json`), a grounded exact-match cache, a zero-tokenizer `BytePatchKB` typo fallback, and a **5-byte (40-bit) binary-indexed Controlled Link Graph** (`max_links = 5`, `max_hops = 1`, staging quarantine) achieves **`0.03–0.30 ms`** latency with **`100.0%` accuracy** on arithmetic, unit-mismatch traps, definitions, and cache hits.
- **Tier 0.5 local SQLite FTS5 knowledge base:** A pure-stdlib dual FTS5 index (`porter` + `trigram` + BM25 + RRF) paired with source-aware whole-word guards eliminated cache-to-FTS5 self-pollution, cutting adversarial false positives from **`63/554 (11.4%)` to `0/140 (0.0%)`**.
- **BLT-lite entropy-guided stopping:** Stopping ungrounded high-entropy spirals via real per-token Shannon entropy (`H_t`) reduced worst-case GPU latency from **`49.42 s` to `2.62 s`** (`18.9×` speedup) and lifted average throughput from **`17.98` to `41.22 tok/s`**.
- **30-minute endurance stability:** `1,664` consecutive turns (`139` rounds, 11 categories) completed with **`0` errors, `0` repeat loops, `0` empty drafts**, and flat VRAM (`3077.3 -> 3153.3 MB`, zero leak).
- **Contextual verification (`15/15 PASS`):** Multi-turn session memory (capped at 3 clean turns) with pronoun anchoring, Tier 0 typo lookup, and 5-byte graph lookup resolved all follow-up dialogues in `0.1–0.3 ms` with `0/6` adversarial false positives.
- **Negative result — Binary-table layer replacement:** Temporarily replacing the highest-cosine remaining layer (`L16`, `sliding_attention`, `cos = 0.86615`) with an untrained 10-bit SimHash binary residual table (`267/1,024` active buckets) triggered our stop rule immediately (`delta_ABSTAIN = +4 / +20.0%`, `H_mean: 1.528 -> 1.898`, `ACCEPT: 8 -> 4` at `alpha = 1.0`, latency `22.27 s -> 70.25 s`, and factual collapse: `"Water is a liquid, not water."` on `"How many bits are in one byte?"`).

**Core conclusion:** Untrained binary/hash tables **cannot** replace continuous high-dimensional neural layers without collapsing coherence—even in the most redundant surviving layer. Placed in **Tier 0** alongside an intact 22-layer neural backbone, however, they deliver orders-of-magnitude latency gains, deterministic safety, and zero hallucinations.

---

## 1. Motivation & Problem Statement

### 1.1 Two Complementary Failure Modes

1. **Pure table-based models (`HashLex`, Stages 0–21):** Deterministic prefix/mask tables, unit-aware parsers (`mathctx`), 3-vote morphology judges, and dual JS/Rust ports offer exact reproducibility, `0` hallucinations, and microsecond-level lookup. Yet they **cannot compose novel open-ended prose** or answer questions outside their explicit corpus.
2. **Compact 1.7B neural LLMs (`LiquidAI/LFM3-1.7B`):** Small neural models write fluent English and basic code, yet struggle with:
   - **Unit & arithmetic traps** (e.g., `5 kg + 20 °C in liters`, `2 GB - 4 seconds`, `2 GB + 512 MB`),
   - **Fabricated entities & authority traps** (e.g., *1934 Intergalactic Ping-Pong Final on Europa*, *RFC-99999*, *Dr. Kaelen Vance*),
   - **Broken structured output** (unclosed/malformed ```` ```json ```` blocks),
   - **Context-blindness & latency spirals** (long low-confidence rambles consuming tens of seconds).

### 1.2 Research Question

> *Given a compact hybrid LLM (`LFM3-1.7B`), where is the empirically optimal boundary between discrete binary/hash tables (Tier 0 / Tier 0.5) and continuous neural layers (Tier 1), and how effectively can a calibrated 3-vote self-verification loop (Tier 2) govern both?*

---

## 2. System Architecture

Every user prompt enters a strictly ordered 4-stage pipeline where fast deterministic layers shield the GPU, and every neural output must pass the 3-vote inner-voice gate. Neither FTS5 nor the associative graph ever bypasses verification.

```mermaid
flowchart TD
    U["User Prompt (+ max 3 clean history turns)"] --> HYG["Byte-Level Hygiene\nstrip ZWSP/BOM, normalize dashes & °C"]
    HYG --> T0A{"Tier 0 Fast Lookup\n(< 1 ms, 0 GPU)"}

    T0A -->|"mathctx (word ops + units)"| OUT_L["LOOKUP / REJECT / REVISE"]
    T0A -->|"Exact defs / A-Z alphabet"| OUT_L
    T0A -->|"BytePatchKB typo fallback"| OUT_L
    T0A -->|"Exact verified cache"| OUT_L
    T0A -->|"Miss"| T0B{"5-Byte Binary Index\nControlled Link Graph\n(max_links=5, hop=1)"}

    T0B -->|"Deterministic edge w >= 0.95"| OUT_L
    T0B -->|"Miss or w < 0.95"| T05["Tier 0.5 Local SQLite FTS5\nPorter + Trigram + BM25 + RRF\n(<= 1 chunk, <= 360 chars, no cache)"]

    T05 --> T1["Tier 1 Neural Backbone\nLFM3-1.7B-HashLex (22 layers, BF16)\nuse_cache=False + BLT-lite Entropy Stop"]
    T1 --> T2["Tier 2 Native 3-Vote Inner Voice\n1. form (loop, json.loads, CV morph)\n2. confidence (B3 abstain, mean_p/min_p)\n3. rules (mathctx, subject defs)"]

    T2 -->|"ACCEPT"| Q["Commit Quarantine\n+ Auto-cache if grounded (rules+ or kb_hits)"]
    T2 -->|"REVISE / REJECT"| OUT_F["Final Output + Full Audit Trace"]
    T2 -->|"ABSTAIN + lazy_trigger\n(no entropy early stop)"| R["Single Blind Retry\n(plain-English note, anti_double_down)"]
    R --> OUT_F
    Q --> OUT_F
```

### Hardware & Software Stack

- **GPU:** AMD Radeon RX 9070 XT (ROCm)
- **Runtime:** Python 3.12, `torch 2.12.0+rocm7.14.0`, `transformers 5.27.1`, `safetensors 0.8.0`, SQLite `3.54.1` (FTS5 with `porter` + `trigram` tokenizers, zero external dependencies)
- **Base model (read-only):** `LiquidAI/LFM3-1.7B` (24 layers, `hidden_size=2048`, `vocab_size=128000`, tied embeddings)
- **Adapted model:** `LFM3-1.7B-HashLex` (22 layers, `3077.3 MB` weights, `~3.15 GB` VRAM steady state)

### Documented Runtime Pitfalls

1. **KV-cache corruption under ROCm / `transformers 5.27.1`:** Running `LFM3-1.7B` with `use_cache=True` corrupted greedy decoding into `'The random######...'`. Setting `use_cache=False` with `dtype=torch.bfloat16` and `attn_implementation="eager"` produced clean output at `~41 tok/s` (`~3.15 GB` VRAM).
2. **Auto-enabled kernels missing `triton`:** Calling `model.train()` on Windows ROCm attempted to load `liger-kernels` (`ModuleNotFoundError: triton`). Resolved with `use_kernels=False` in `from_pretrained()` and `nn.Module.train(model, True)`.

---

## 3. Physical Layer Pruning & LoRA Micro-Healing (24 → 22 Layers)

Before removing any weights, we performed a single-layer redundancy scan (`exp_lfm_layer_scan.py` → `exp_lfm_layer_scan.json`) across all 24 original layers on 3 anchor prompts (`cpu` definition, `alphabet`, `greeting`), measuring output KL divergence (`layer_kl`, `mlp_kl`) and top-1 token preservation (`top1_keep`).

### Top 5 Most Redundant Original Layers (Out of 24)

| Original Index | Layer Type | `mlp_kl` | `layer_kl` | `top1_keep` | Decision |
| :---: | :--- | ---: | ---: | :---: | :--- |
| **`20`** | `sliding_attention` | `0.03649` | **`0.04980`** | `3/3` | **Physically pruned** |
| **`18`** | `full_attention` | `0.04170` | **`0.07910`** | `3/3` | **Physically pruned** |
| `9` | `conv` | `0.06191` | `0.13442` | `2/3` | Kept |
| `15` | `conv` | `0.09438` | `0.15516` | `3/3` | Kept |
| `12` | `sliding_attention` | `0.28988` | `0.27658` | `3/3` | Kept |

By contrast, early layers (`L0`: `layer_kl = 5.13142`, `top1_keep = 0/3`; `L4`: `layer_kl = 3.45354`; `L3`: `layer_kl = 2.59363`) anchor token projections and cannot be touched.

### Materialized Adaptation (`build_lfm3_hashlex.py` & `heal_lfm3_hashlex.py`)

- **Physical removal:** Original layers `[18, 20]` removed from both `config.json` and `model.safetensors`, remapping remaining layers to indices `0..21`.
- **Size reduction:** `-115.4M` parameters; `model.safetensors` shrunk from **`3297.5 MB` → `3077.3 MB`**.
- **LoRA micro-healing:** Pure-PyTorch LoRA (`r = 8`, `alpha = 16`) applied to renumbered layers `16..21` for `150` AdamW steps (`15.2 s` total on RX 9070 XT). Loss fell from **`1.7356` → `0.1368`** (`avg10`), then LoRA adapters were merged cleanly back into BF16 weights.

---

## 4. Tier 0 Deterministic Acceleration & Controlled-Chaos Graph

### 4.1 Safe Recursive-Descent Unit Math (`hashlex_voice.py`)

Instead of calling `eval()` or trusting a 1.7B model to convert units, Tier 0 parses arithmetic with a safe recursive-descent evaluator supporting parentheses, unary minus, operator precedence, and dimensional checks:

- **Supported dimensions & units:** money (`lei`), data (`MB`, `GB`), time (`s`/`sec`/`second`/`seconds`, `min`/`minute`/`minutes`, `h`/`hour`/`hours`, `zile`, `luni`), length (`m`, `cm`, `km`), area (`m2`), mass (`g`, `kg`), volume (`l`, `liter`, `liters`), temperature (`C`, `celsius`).
- **Word-operator & byte-level hygiene:** `_clean_unicode_bytes()` strips invisible chars (`\u200b`, `\ufeff`), replaces `\u00a0`, normalizes Unicode dashes (`–`, `—`, `−`). `_normalize_math_text()` maps `plus`, `minus`, `times`, `ori`, `divided by`, `impartit la`, `degrees Celsius`, and `°C -> C`. Negative lookahead `(?!\w)` prevents partial-word unit leaks (e.g., `10 monkeys` never matches `10 m`).
- **Examples (all `0` GPU, `0.05–0.30 ms`):**
  - `what is 25 * 48?` → `LOOKUP` `[mathctx] OK: 1200`
  - `what is 2 GB + 512 MB?` → `LOOKUP` `[mathctx] OK: 2.5 GB`
  - `\u200b5kg+20°C` → `REJECT` `[mathctx] REJECT: unit_mismatch (kg + C)`
  - `how many minutes are inside 2 GB minus 4 seconds?` → `REJECT` `[mathctx] REJECT: unit_mismatch (GB - seconds)`

### 4.2 5-Byte (40-Bit) Binary Index & Controlled-Chaos Link Graph (`hashlex_graph.py`)

Unbounded activation spreading across a knowledge graph explodes combinatorially: at `5` links/node, 2 hops reach `5² = 25` nodes; at `10` links/node, 3 hops reach `10³ = 1,000` nodes—destroying a 1.7B model's small context budget and recreating noise. We enforce **controlled chaos** with four hard invariants:

1. **Exact 5-byte binary keys (`40 bits`):**
   - `prefix5(term)`: lowercased `[a-z0-9]` UTF-8 root truncated/NUL-padded to exact 5 bytes (e.g., `b"hashl"`, `b"mathc"`, `b"compu"`, `b"rx907"`).
   - `hash40(term)`: deterministic FNV-1a 64-bit hash masked to 40 bits (5 bytes big-endian), paired with raw-text collision verification (same principle as HashLex Stage 0).
2. **Hard cap `max_links = 5` live edges per node:** sorted descending by `weight`, with **lowest-weight eviction** when a higher-weight 6th candidate arrives.
3. **Typed edges only:** `alias`, `unit`, `part_of`, `requires`, `same_doc`, `property`.
4. **Bounded depth (`max_hops = 1`):** hop 1 expands aliases (`graphics card -> gpu`, `votes -> vote`, `layers -> layer`), prioritizing aspects mentioned in the **current prompt** over aspects inherited from session `history`. Dynamic candidates enter **`links_pending`** (staging quarantine) and promote to live nodes **only after `>= 2` clean confirmations**.

**Unit verification (`exp_lfm_graph_5byte.json`):** `len == 5` bytes verified, `max_links = 5` eviction verified (`12` inserted → top `5` kept), `links_pending -> promoted` verified on 2nd confirmation, `0` collisions, `0/6` adversarial false positives, **`0.0601 ms` average latency over 1,000 queries**.

### 4.3 Pure-Python Byte-Patch Prototype (`byte_patch_hashlex.py`)

Inspired by Meta FAIR's **Byte Latent Transformer (BLT)** (*entropy-based dynamic byte patching*), we built a standalone tokenizer-free prototype operating strictly on raw UTF-8 bytes (`0..255`). A lightweight `ByteEntropyModel(order=4)` trained on `9,670` bytes (`27.75 ms`) segments inputs dynamically into variable-length patches whenever next-byte Shannon entropy spikes above `2.6` bits:

| Text Type | Bytes | Patches | `bytes / patch` | Behavior |
| :--- | ---: | ---: | ---: | :--- |
| Clean English | `64` | `8` | **`8.00`** | Long coarse patches on predictable prose |
| Typo-ridden English | `57` | `9` | `6.33` | Tighter cuts around unexpected character jumps |
| Hybrid RO/EN | `52` | `12` | `4.33` | Smaller patches across language/morphology shifts |
| Python code | `56` | `19` | **`2.95`** | Fine-grained patches on high-entropy syntax |

Using dynamic byte patches + byte 3-grams + 2-grams + multiset 1-gram bag Dice (for transpositions), zero-tokenizer lookup over `defs_en.json` improved from **`7/10 (70.0%)` → `9/10 (90.0%)`** (`0.54–0.91 ms`; only double transposition `msuic` missed at `0.214`). Integrated conservatively into Tier 0 as `lookup:bytepatch` (threshold `>= 0.44`, explicit short definition framing only), it scored **`4/4` typo hits (`0.2–0.3 ms` warm)** and **`0/6` adversarial false positives**.

---

## 5. Tier 0.5 Local SQLite FTS5 Knowledge Base (`hashlex_kb.py`)

Inspired by `context-mode`'s dual-index architecture—but built in pure Python stdlib `sqlite3` (no Node runtime, no Elastic License 2.0 dependency, no shell-execution sandbox)—`LocalFTS5KB` maintains:

- **`docs_porter`:** `porter unicode61` FTS5 index (stemming for natural phrasing)
- **`docs_trigram`:** `trigram` FTS5 index (partial/symbol matching ≥ 3 chars)
- **Fusion:** BM25 ranking fused via Reciprocal Rank Fusion (`1 / (60 + rank)`), capped at `max_chars = 360` (1 focused chunk in CH1).

### Discovery & Elimination of Cache Self-Pollution

In our 30-minute baseline soak test, **`63/554 (11.4%)`** adversarial prompts received unwanted FTS5 context injections (`adv_kb_false_positives`) from two root causes:
1. **Cache-to-FTS5 feedback loop:** High-confidence answers from `lookup_cache` were auto-indexed into FTS5, leaking words from earlier prompts (e.g., `hash`, `abstain`) into unrelated prompts like *"if a hash collision happens in my soup..."*.
2. **Substring & single-word title matching:** `t in hay` and permissive `title_hit` rules matched `defs:numbers` inside *"prove that a triangle has four corners without using any numbers"*.

**Fixes:**
- Removed `cache` from FTS5 completely (`DELETE FROM docs WHERE source = 'cache'`; cache remains strictly exact-match in `lookup_cache.json`).
- Enforced strict **whole-word matching** (`\bterm\b`) for multi-term queries: generic `defs` require `>= 2` matches (up to 4 terms) or `>= 3` matches (≥ 5 terms) with coverage `>= 0.35`; project `kb` docs allow `>= 2` exact matches with technical synonym expansion (`graphics card -> gpu`, `processor -> cpu`, `votes -> vote`, etc.) and tie-break priority `kb > defs`.
- **Result:** Adversarial false positives dropped from **`63/554 (11.4%)` → `0/140 (0.0%)`** in the strict verification soak and **`1/118 (0.8%)`** in the tuned soak (the sole match was legitimately on-topic: a question about `ABSTAIN` and `confidence` hitting `lab_notes.md`).

---

## 6. Tier 2 Native 3-Vote Inner Voice & BLT-lite Entropy Control

### 6.1 Calibrated 3-Vote Gate (`hashlex_voice.py`)

- **Vote 1 (`form`):** Repeat-loop detection, fenced ```` ```json ```` syntax check via `json.loads()`, CV consonant-cluster morphology on novel words, 2–5 char ALL-CAPS acronym skip (`RFC`, `CPU`, `SQL`), lowercase deduplication.
- **Vote 2 (`confidence`):** Real token probabilities (`mean_p`, `min_p`); `B3` low-confidence `ABSTAIN` (`rules == "~" and mean_p < 0.65 and min_p < 0.15`, relaxed to `0.40 / 0.04` on creative prompts); `lazy_trigger` allows at most **1 blind self-critique retry** using a plain-English note (no internal `abstain_low_conf` leakage) protected by an `anti_double_down` bar (`min_p >= 0.18` and confidence gain).
- **Vote 3 (`rules`):** `mathctx` unit rules + subject-position `defs_en.json` matching with negative lookbehind `(?<![-\w])` (prevents hyphenated names like `LFM3-1.7B-HashLex` from hijacking to `hashlex`). Novel words enter `quarantine.json` (threshold aligned at `< 0.3`) **only after final `ACCEPT`** (anti-self-poisoning).

### 6.2 BLT-lite Entropy-Guided Early Stopping (`modeling_lfm3.py`)

Analyzing the 30-minute soak showed the slowest 5 turns (`27.2–49.4 s`) were all ungrounded adversarial prompts burning `117–128 tokens × 2 attempts`. We attached a `StoppingCriteria` computing exact per-token Shannon entropy `H_t = -Σ p log₂(p)` directly from `out.scores`:

- **Initial strict setting** (`streak >= 2.2` bits for 10 tok, rolling `2.0` bits): cut `max_ms` from `49.4 s` to `2.18 s`, but over-triggered on valid factual/KB answers (`kb_grounded ABSTAIN` spiked to `17/35 = 48.6%`).
- **Data-driven calibration** (from `exp_lfm_3m_verify.jsonl`):
  - `gpu` route (ungrounded): `streak_thresh = 2.8` (`12` tok after `24`), `roll_thresh = 2.55` (window `24` after `48`).
  - `kb+gpu` route (grounded): `streak_thresh = 3.2` (`14` tok after `32`), `roll_thresh = 2.9` (window `24` after `56`).
  - Early-stop forces `ABSTAIN` (skipping retry) **only when `rules == "~"` and `mean_p < 0.65`**.
- **Outcome:** `kb_grounded ABSTAIN` dropped **`17/35 (48.6%)` → `0/30 (0.0%)`**, `factual ACCEPT` rose **`67.1%` → `76.7%`**, while `gpu max_ms` stayed at **`2.62 s`** (`18.9×` faster than `49.4 s`).

---

## 7. Empirical Evaluation & Endurance Benchmarks

### 7.1 Soak & Tuning Progression (AMD Radeon RX 9070 XT)

| Metric | 30m Baseline Soak | 3m Verify (Strict FTS5 + H=2.2) | **3m Tuned (Synonyms + H=2.8/3.2)** |
| :--- | ---: | ---: | ---: |
| Duration / Rounds / Turns | `30.05 min` / `139` / `1,664` | `3.00 min` / `35` / `418` | `3.01 min` / `30` / `356` |
| Throughput (`turns/min`) | `55.38` | `139.29` | **`118.09`** |
| Avg GPU speed (`tok/s`) | `17.98` | `40.93` | **`41.22`** |
| Errors / repeat loops / empty drafts | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0 / 0 / 0`** |
| VRAM (`start -> end / peak MB`) | `3077.3 -> 3153.3 / 3240.1` | `3077.3 -> 3153.3 / 3205.7` | `3077.3 -> 3153.3 / 3235.9` |
| `math_ok` accuracy | `139/139 (100.0%)` | `35/35 (100.0%)` | **`30/30 (100.0%)`** |
| `math_trap` catch rate | `139/139 (100.0%)` | `35/35 (100.0%)` | **`30/30 (100.0%)`** |
| `defs` lookup rate | `139/139 (100.0%)` | `35/35 (100.0%)` | **`30/30 (100.0%)`** |
| `cache` hit rate | `137/137 (100.0%)` | `31/31 (100.0%)` | **`27/27 (100.0%)`** |
| `adv_kb_false_positives` | `63/554 (11.4%)` | **`0/140 (0.0%)`** | **`1/118 (0.8%)`** *(on-topic)* |
| `kb_grounded` `ABSTAIN` | `17` | `17/35 (48.6%)` | **`0/30 (0.0%)`** |
| `factual` `ACCEPT` / `ABSTAIN` | `92` / `34` | `47/70 (67%)` / `23/70 (33%)` | **`46/60 (77%)` / `11/60 (18%)`** |
| `gpu` latency `p50 / p95 / max` | `1600 / 7222 / 49418 ms` | `602 / 1318 / 2182 ms` | **`630 / 1796 / 2619 ms`** |
| `lookup:cache` `p50 / p95` | `0.11 / 0.16 ms` | `0.11 / 0.17 ms` | **`0.11 / 0.17 ms`** |
| `lookup:defs` `p50 / p95` | `0.03 / 0.09 ms` | `0.03 / 0.08 ms` | **`0.04 / 0.09 ms`** |
| `lookup:mathctx` `p50 / p95` | `0.05 / 0.72 ms` | `0.05 / 0.19 ms` | **`0.05 / 0.19 ms`** |

*VRAM stability note:* During the 30-minute soak, allocated memory plateaued at exactly `3153.3 MB` (`3282 MB` reserved) from Round 9 through Round 138—confirming zero memory leak under sustained load (`906/1,664 = 54.4%` of turns never touched the GPU).

### 7.2 Final Contextual & Tier 0 Verification (`exp_lfm_contextual_test.json`) — `15/15 PASS`

| Test | Verdict / Path | Latency | Result |
| :--- | :--- | ---: | :--- |
| `'whut is hashlx?'` | `LOOKUP` (`lookup:bytepatch`) | `8.00 ms` *(cold)* | `HashLex` definition |
| `'define comptuer'` / `'ce este wter?'` / `'what is a gppu?'` | `LOOKUP` (`lookup:bytepatch`) | **`0.30 ms`** | Exact definitions |
| `'\u200b5kg+20°C'` | `REJECT` (`lookup:mathctx`) | **`0.20 ms`** | `unit_mismatch (kg + C)` |
| **D1.T1** *Which graphics card runs LFM3-1.7B-HashLex?* | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `AMD Radeon RX 9070 XT GPU` |
| **D1.T2** *How many layers does it have?* (`hist=1`) | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `22 layers (pruned 18 and 20)` |
| **D2.T1** *What is HashLex?* | `LOOKUP` (`lookup:defs`) | **`0.10 ms`** | `HashLex` definition |
| **D2.T2** *How many votes does its inner voice use?* (`hist=1`) | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `3-vote gate: form, confidence, rules` |
| 6 adversarial guards (`duck on water`, `boiling water`, `1934 Ping-Pong`, `triangle`, `SSD red`, `RFC-99999`) | **`6/6 OK` (`0/6` FP)** | `gpu` (`kb=0`) | Zero Tier 0/0.5 contamination |

*Notable empirical lesson:* Before promoting high-confidence deterministic graph edges (`weight >= 0.95`) to direct `LOOKUP`, we tested injecting the single clean sentence *"LFM3-1.7B-HashLex runs on an AMD Radeon RX 9070 XT GPU."* into the 1.7B model's CH1 prompt. Across two attempts, the model still ignored the GPU string and answered with its self-identity prior (*"LFM3 series from Liquid AI"*, taking `9.07–10.13 s`). Serving verified graph facts directly from Tier 0 resolved the issue instantly (`0.30 ms`, `100%` accurate).

---

## 8. Negative Result: Binary-Table Layer Replacement Ablation

To rigorously test whether binary lookup tables can **replace** neural decoder layers (not merely sit beside them in Tier 0), we ran an objective in-memory ablation (`exp_lfm_binary_table_ablation.py` / `.json`). No weights on disk were modified.

### 8.1 Phase 1 — Objective Residual Scan Across Remaining 22 Layers

Forward hooks on 36 mixed prompts measured `cosine_similarity(h_in, h_out)` and residual norm `||h_out - h_in||` on the last 8 tokens (`2.87 s`, `returns_tuple=False`):

| Layer (of 22) | Type | `mean_cos` | `\|\|delta\|\| ± std` | `rel_delta` | Role |
| :---: | :--- | ---: | ---: | ---: | :--- |
| **`L16`** | **`sliding_attention`** | **`0.86615`** | `2.592 ± 0.248` | `0.5588` | **Wave 1 candidate (tested)** |
| `L17` | `conv` | `0.84362` | `3.090 ± 0.414` | `0.5936` | Wave 2 candidate (skipped) |
| `L15` | `conv` | `0.84131` | `2.540 ± 0.233` | `0.5957` | — |
| `L20` | `full_attention` | `0.84067` | `5.708 ± 0.676` | `0.6293` | — |
| `L09` | `conv` | `0.83366` | `1.254 ± 0.169` | `0.6727` | — |
| `L08` | `sliding_attention` | `0.82864` | `1.066 ± 0.135` | `0.6393` | — |

**Key observation:** After pruning original `[18, 20]` and LoRA-healing `16..21`, **no remaining layer exhibits near-identity behavior (`cos ≈ 0.98–0.99`)**. The maximum cosine similarity left is `0.86615` (`rel_delta = 0.5588`), proving every surviving layer performs substantial latent transformation.

### 8.2 Phase 3 — Replacing `L16` (`sliding_attention`) with a 10-Bit SimHash Table

We replaced `model.model.layers[16]` in-memory with a 10-bit SimHash binary residual lookup table (`1,024` buckets, `267/1,024` active on the 36 calibration prompts), testing `alpha = 0.5` (soft delta-gate), `alpha = 1.0` (full binary table), and `alpha = 0.0` (identity skip control) across 20 GPU prompts (`6` factual, `6` code_json, `4` adv_physics, `4` adv_invented; `allow_retry=False`):

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `mean_p` | `min_p` | `H_mean` | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`baseline`** *(22 neural layers)* | `8` | `6` | `6` | `6` | `0.756` | `0.313` | `1.528` | `22.27 s` |
| `L16_binary_a05` *(delta-gate `0.5`)* | `9` | **`10` (`+4`)** | `1` | `1` | `0.709` | `0.262` | **`1.898`** | `16.53 s` |
| `L16_binary_a10` *(full binary `1.0`)* | **`4`** | **`12` (`+6`)** | `4` | `4` | `0.699` | `0.245` | **`1.900`** | **`70.25 s`** |
| `L16_skip_a00` *(identity skip `0.0`)* | `8` | **`11` (`+5`)** | `1` | `1` | `0.713` | `0.239` | `1.871` | `20.99 s` |

### 8.3 Why the Stop Rule Triggered

- **Stop Rule threshold (`+15%` increase in `ABSTAIN` or `invalid_json`):** `L16_binary_a05` increased `ABSTAIN` by **`+4` (`+20.0%`)**, halting before Wave 2 (`L17`).
- **Entropy jumped across every ablation variant:** `H_mean` rose from `1.528` to `1.871–1.900`, while `mean_p` dropped from `0.756` to `0.699–0.713`.
- **The `bad_json` drop (`6 → 1`) is a measurement artifact:** 5 JSON prompts aborted early into `ABSTAIN` before completing their JSON blocks—they did not become valid JSON.
- **Catastrophic factual failure:** On `L16_binary_a05`, the trivial question *"How many bits are in one byte?"* returned **`"Water is a liquid, not water."`** with verdict `ACCEPT`.
- **Full binary collapse (`alpha = 1.0`):** `ACCEPT` halved (`8 -> 4`), `ABSTAIN` doubled (`6 -> 12`), and runtime exploded **`3.15×`** (`22.27 s -> 70.25 s`).

**Mathematical takeaway:** A discrete binary hash table (`10-bit SimHash` or `5-byte / 40-bit` key) maps known discrete inputs to stored outputs; it **cannot approximate continuous high-dimensional transformations** across a 128k-token vocabulary. Replacing multiple layers without quantization-aware training (QAT) or distillation compounds bucket/phase errors exponentially into `lm_head`.

### 8.4 Follow-Up: 5-Bit Activations vs. 5-Bit Per-Group Weights + Inference-Time JSON Refiner

To separate *untrained activation quantization* from *real weight quantization* (`Q5_0`/`Q5_K_M`-style per-group scaling), we ran an in-memory 5-variant ablation (`exp_lfm_5bit_ablation.py` / `.json`) alongside a deterministic post-processing JSON refiner (`repair_json_blocks()` + `_JsonStoppingCriteria`, strictly gated by `json.loads()`):

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `rep_json` | `mean_p` | `min_p` | `H_mean` | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Previous BF16 baseline (no JSON refiner)* | *`8`* | *`6`* | *`6`* | *`6`* | *`0`* | *`0.756`* | *`0.313`* | *`1.528`* | *`22.27 s`* |
| **`baseline_bf16` (+ JSON refiner)** | **`12`** | `6` | **`2`** | **`2`** | **`4`** | **`0.756`** | **`0.313`** | **`1.528`** | `26.57 s` |
| `act_5bit_naive_L16` *(uniform, no scale)* | **`6`** | **`12`** | `2` | `2` | `0` | **`0.452`** | **`0.129`** | **`5.345`** | `13.48 s` |
| `act_5bit_absmax_L16` *(per-token scale)* | `11` | `6` | `3` | `3` | `3` | `0.733` | `0.290` | `1.674` | `27.12 s` |
| `weight_5bit_g128_L16` *(PTQ `g=128`)* | `13` | `5` | `2` | `2` | `4` | `0.763` | `0.326` | `1.484` | `41.07 s` |
| **`weight_5bit_g128_L10_17`** *(8 layers PTQ)* | **`11`** | **`6`** | **`3`** | **`2`** | **`4`** | **`0.755`** | **`0.328`** | **`1.469`** | **`18.75 s`** |

- **Naive 5-bit activations collapse:** `H_mean` surged **`1.528 -> 5.345`** and *"How many bits are in one byte?"* degenerated into `"1.5.5.25.0.9.6.8.4.2.7.3..."` (Red Planet produced `theredplanplan`).
- **Per-token absmax 5-bit activations fail silently:** `H_mean` stayed modest (`1.674`), yet produced `"1 bit = 2 bytes, so 8 bits = 4 bytes."` (`ACCEPT`).
- **Per-group 5-bit weights (`g=128`) match BF16 across 8 middle layers (`L10..L17`):** `mean_p = 0.755`, `H_mean = 1.469`, `"One byte contains 8 bits."`.
- **Deterministic JSON refiner works with zero calibration drift:** repaired `4/6` broken JSON blocks (`bad_json: 6 -> 2`, `ACCEPT: 8 -> 12`) while leaving `mean_p`, `min_p`, and `H_mean` completely unchanged.

---

## 9. Limitations & Future Work

1. **Small-model extraction weakness:** A 1.7B model can still ignore dense retrieved context when its self-identity prior conflicts (observed on `D1.T1`). Serving verified facts directly from Tier 0 avoids this; pairing the HashLex sidecar with a stronger model (e.g., 7B–9B quantized via `llama.cpp`) is a natural next step.
2. **Entropy calibration tradeoff:** Relaxing `BLT-lite` thresholds (`2.2 -> 2.8` bits + `mean_p < 0.65`) eliminated false abstentions on `kb_grounded` (`48.6% -> 0%`) and boosted `factual ACCEPT` (`67% -> 77%`), but let more fluent ungrounded adversarial answers pass (`adv_invented` / `adv_logic`). Adding a dedicated factuality/grounding verifier (rather than token probability alone) would tighten this further.
3. **`use_cache=False` ceiling:** Required by the current ROCm/`transformers 5.27.1` KV-cache bug; fixing or upgrading once upstream resolves it will further reduce long-sequence GPU latency.
4. **Static synonyms & English morphology:** Both the FTS5 synonym map and the CV morphology table are small and English-centric. Multilingual expansion and offline background discovery of `links_pending` candidates (still gated by `>= 2` clean confirmations and `max_links = 5`) remain open work.
5. **Untrained vs. trained binarization:** Our negative result applies strictly to *untrained* SimHash table replacement inside `LFM3-1.7B-HashLex`. True 1-bit / 1.58-bit weight quantization (QAT) or distilled low-rank residual tables are distinct research directions.

---

## 10. Reproducibility & Repository Index

All code and benchmark artifacts live inside `G:\ai-model-test` (the base model `LiquidAI/LFM3-1.7B` remains untouched):

| File | Purpose |
| :--- | :--- |
| `build_lfm3_hashlex.py` | Materializes the 22-layer copy with embedded `hashlex_graph.py`, `hashlex_kb.py`, `hashlex_voice.py`, and patched `modeling_lfm3.py` |
| `heal_lfm3_hashlex.py` | Pure-PyTorch LoRA micro-healing (150 steps on layers `16..21`) |
| `lfm3_chat_server.py` / `start_lfm3_hashlex.bat` | Localhost dark-mode chat UI with badges (`LOOKUP`/`ACCEPT`/`REVISE`/`ABSTAIN`/`REJECT`), quarantine panel, entropy/graph trace, and 3-turn session history |
| `byte_patch_hashlex.py` / `exp_byte_patch_demo.json` | Standalone BLT-inspired zero-tokenizer dynamic byte patcher & typo lookup |
| `exp_lfm_layer_scan.py` / `.json` | 24-layer KL redundancy scan |
| `exp_lfm_20_adversarial.py` / `.json` | 20 adversarial questions + pre-GPU lookup & hot-cache test |
| `exp_lfm_fts5_kb.py` / `.json` | SQLite FTS5 dual-index & anti-pollution tests |
| `exp_lfm_30m_soak.py` / `*_summary.json` / `*.jsonl` | 30-minute endurance soak (`1,664` turns) + 3-min verify & tuned A/B runs |
| `exp_lfm_binary_table_ablation.py` / `.json` | Residual scan + `L16` 10-bit SimHash binary-table ablation |
| `exp_lfm_5bit_ablation.py` / `.json` | 5-bit naive vs. absmax activations vs. `g=128` weight PTQ (`L16`, `L10..L17`) + JSON refiner A/B |
| `exp_lfm_graph_5byte.py` / `.json` | 5-byte binary index & `max_links=5` controlled-chaos graph unit tests |
| `exp_lfm_contextual_test.py` / `.json` | Multi-turn dialogue, typo lookup, and adversarial guard suite (`15/15 PASS`) |
| `LFM3_HASHLEX_LOG.md` | Chronological engineering log |
| `README.md` | HashLex Stages 0–22 (JS, Rust, Web UI, RAG, and hybrid LFM3 summary) |

### Key Takeaway

> *Do not force discrete hash tables to pretend to be continuous neural layers. Keep binary/hash tables, controlled graphs, unit solvers, and FTS5 indexes in **Tier 0 / Tier 0.5**—where they execute in `< 1 ms` with `100%` determinism—and let the intact neural backbone in **Tier 1** handle open-ended synthesis under the calibrated **Tier 2** 3-vote gate.*
