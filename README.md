
# HashLex & LFM3-1.7B-HashLex — Interactive Lab & Experimental Research Report

**Hybridizing Deterministic Tables and Compact Neural Language Models: Tier 0 Symbolic Acceleration, Controlled Associative Graphs, 3-Vote Self-Verification, Entropy-Guided Stopping, Negative Results on Binary-Table Layer Replacement, and the Browser Interactive Lab (`index.html`).**

---

## Table of Contents

1. [Repository Overview](#1-repository-overview)
2. [Interactive Browser Lab (`index.html`) — Complete Module & UI Reference](#2-interactive-browser-lab-indexhtml--complete-module--ui-reference)
   - [2.1 Static Recorded Session Replay (`#replaybox`)](#21-static-recorded-session-replay-replaybox)
   - [2.2 Section 1: Letter Model (n-gram 1–3, 5 variants) + Probabilities](#22-section-1-letter-model-n-gram-13-5-variants--probabilities)
   - [2.3 Section 2: Word Model + Context (Subject) + Soft Attention](#23-section-2-word-model--context-subject--soft-attention)
   - [2.4 Section 3: Human Feedback Morphology Lab (`MorphLM`)](#24-section-3-human-feedback-morphology-lab-morphlm)
   - [2.5 Inspector Panel (Last Step Trace)](#25-inspector-panel-last-step-trace)
   - [2.6 Section 4: School (Curriculum) & Snapshots](#26-section-4-school-curriculum--snapshots)
   - [2.7 Section 5: Chat (Local RAG + Optional Wikipedia/Web/Reddit Search)](#27-section-5-chat-local-rag--optional-wikipediawebreddit-search)
   - [2.8 Section 6: Map of Table Neurons & Inner Voice (Quarantine)](#28-section-6-map-of-table-neurons--inner-voice-quarantine)
   - [2.9 URL Hash Modes, Local Storage Keys & Optional Server API](#29-url-hash-modes-local-storage-keys--optional-server-api)
   - [2.10 Running the Interactive Lab Locally](#210-running-the-interactive-lab-locally)
3. [Research Report: Hybridizing Deterministic Tables and Compact Neural Language Models](#3-research-report-hybridizing-deterministic-tables-and-compact-neural-language-models)
   - [3.1 Abstract & Core Conclusion](#31-abstract--core-conclusion)
   - [3.2 Motivation & Problem Statement](#32-motivation--problem-statement)
   - [3.3 System Architecture (4-Stage Pipeline)](#33-system-architecture-4-stage-pipeline)
   - [3.4 Hardware, Software Stack & Documented Runtime Pitfalls](#34-hardware-software-stack--documented-runtime-pitfalls)
   - [3.5 Physical Layer Pruning & LoRA Micro-Healing (24 → 22 Layers)](#35-physical-layer-pruning--lora-micro-healing-24--22-layers)
   - [3.6 Tier 0 Deterministic Acceleration & Controlled-Chaos Graph](#36-tier-0-deterministic-acceleration--controlled-chaos-graph)
   - [3.7 Tier 0.5 Local SQLite FTS5 Knowledge Base (`hashlex_kb.py`)](#37-tier-05-local-sqlite-fts5-knowledge-base-hashlex_kbpy)
   - [3.8 Tier 2 Native 3-Vote Inner Voice & BLT-lite Entropy Control](#38-tier-2-native-3-vote-inner-voice--blt-lite-entropy-control)
   - [3.9 Empirical Evaluation & Endurance Benchmarks](#39-empirical-evaluation--endurance-benchmarks)
   - [3.10 Negative Result: Binary-Table Layer Replacement Ablation](#310-negative-result-binary-table-layer-replacement-ablation)
   - [3.11 Follow-Up: 5-Bit Activations vs. 5-Bit Per-Group Weights + JSON Refiner](#311-follow-up-5-bit-activations-vs-5-bit-per-group-weights--json-refiner)
   - [3.12 Limitations & Future Work](#312-limitations--future-work)
   - [3.13 Reproducibility & Repository Index](#313-reproducibility--repository-index)
4. [Citation & Attribution](#4-citation--attribution)
5. [License](#5-license)

---

## 1. Repository Overview

This repository combines two concrete artifacts investigating the boundary between **discrete deterministic tables** and **continuous neural language models**:

1. **`index.html` — Logical Tables Interactive Lab:** A browser-based, build-free ES-module interface that exposes lookup-table generation, probability scoring, morphology feedback, a staged school curriculum, local document RAG, optional server-assisted web search, and a real-time 2D Canvas neuron/quarantine map driven by the 3-vote inner voice. Everything visible comes from count tables and scores with an explicit trace; it is not a general LLM and can return `no_context` or broken sentences.
2. **`research.md` — Experimental Research Report (`LFM3-1.7B-HashLex`):** Complete documentation of adapting `LiquidAI/LFM3-1.7B` (24 hybrid layers → 22 layers) on an AMD Radeon RX 9070 XT (ROCm, BF16, ~3.15 GB VRAM), combining Tier 0 deterministic solvers, a 5-byte (40-bit) binary-indexed controlled link graph, a pure-Python BLT-inspired `BytePatchKB`, a Tier 0.5 dual SQLite FTS5 knowledge base, a Tier 2 3-vote inner voice, BLT-lite entropy-guided stopping, 30-minute endurance soak tests, and negative ablation results on untrained binary-table layer replacement.

---

## 2. Interactive Browser Lab (`index.html`) — Complete Module & UI Reference

`index.html` loads ES modules directly from `./src/` and static corpora from `./corpus/`:
- **Modules:** `./src/tabular.js` (`TabularLM`, `DEMO_CORPUS`, `EOS`), `./src/word_tabular.js` (`WordLM`), `./src/morph.js` (`MorphLM`), `./src/template_index.js` (`TemplateIndex`), `./src/inner_loop.js` (`NeuronStore`, `innerLoop`, `CFG`, `resonanceOf`), `./src/morphology.js` (`voteCandidate`, `votesText`), `./src/curriculum.js` (`Curriculum`, `STAGES`, `ALPHABET`), `./src/rag.js` (`DocIndex`, `answer`, `answerFromWeb`, `contentStems`), `./src/treemap.js` (`drawChristmasTreeMap`, `COLORS`).
- **Corpora:** `./corpus/alphabet_en.json`, `./corpus/defs_en.json`, `./corpus/words.json`, `./corpus/base_en.json`, `./corpus/chat_en.json`, `./corpus/docs_en.json`, `./corpus/replay_en.json`.

### 2.1 Static Recorded Session Replay (`#replaybox`)
- Reads one static JSON file (`./corpus/replay_en.json`) and displays a recorded session step by step (chat log, neuron map canvas `#rcv`, coherence chart `#rcc`, and inner-voice journal `#rpj`).
- **Privacy guarantee:** Nothing is learned, stored, or sent anywhere during replay.
- **Controls:** `Play` / `Pause`, `Step`, `Restart`, speed selector (`0.5x`, `1x`, `2x`).
- Displays real engine output recorded once on a fixed script (chat, inner voice, quarantine map).

### 2.2 Section 1: Letter Model (n-gram 1–3, 5 variants) + Probabilities
- **Corpora:** `Demo (hello world)` (`DEMO_CORPUS`) or `English alphabet (a-z)` (`./corpus/alphabet_en.json`).
- **Controls:** prefix input (`#lp`, default `"he"` or `"a"` for alphabet), temperature slider (`#lt`, range `0.05`–`1.5`, step `0.05`, default `0.15`), `Generate` button.
- **Output:** generated text with `[stop: ...]` status, top-5 next-symbol probability bar chart (`<eos>` displayed as `EOS`), and step-by-step trace sent to the Inspector (`symbol`, `score`, `variant`, per-order table contributions `o1/o2/o3`).

### 2.3 Section 2: Word Model + Context (Subject) + Soft Attention
- **Corpus:** `./corpus/defs_en.json` grouped by context (`ctx`).
- **Controls:** subject context dropdown (`#wc`), prefix input (`#wp`, default `"is"`), soft attention selector (`#ws`: `off` = `null`, `0.1` default, `0` = hard cut).
- **Output:** generated sentence with `[stop: ...]` status and Inspector trace showing per-step `word`, `score`, `attention` (`a`), `tables_matched` (`ordersMatched`), `level` (`maxLevel`), and table contributions.

### 2.4 Section 3: Human Feedback Morphology Lab (`MorphLM`)
- **Configuration:** suffixes `["able", "er", "ing"]`, roots `["work", "walk", "read", "teach", "sing", "play", "bake", "dance", "write"]`.
- **Controls:** root dropdown (`#mr`), `Propose form`, `👍 good` (`accept`), `👎 wrong` (`reject`), suffix dropdown (`#mx`) + `✏️ fix it` (`fix`).
- **Persistence & Portability:** state persisted in `localStorage` under `logical-tables-morph-en-v1`; includes `Export JSON`, `Import JSON`, and `Reset` buttons.
- **Inspector output:** proposed form, probability distribution over suffixes, feedback kind, correction target, and exact weight updates (`table`, `key`, `suffix`, `delta`).

### 2.5 Inspector Panel (Last Step Trace)
- Renders formatted JSON for the last action across Sections 1–3 and RAG lookups, normalizing internal field names (`steps`, `word`, `score`, `attention`, `tables_matched`, `level`, `next_letter`, `symbol`, `variant`, `tables`, `proposal`, `probabilities`, `form`, `correct`, `updates`, `table`, `key`, `suffix`).

### 2.6 Section 4: School (Curriculum) & Snapshots
- Four progressive stages (`STAGES`): `1. letters`, `2. syllables`, `3. words`, `4. sentences`.
- **Unlocking rule:** A stage unlocks only when the stage below has enough items. An item is accepted only if its constituent parts were learned first (a syllable needs known letters, a word needs known syllables, a sentence needs known words).
- **Chat gating:** Chat learns new words only after stage 3 (`words`) is open.
- **Controls:** stage dropdown, item input, `Teach`, `Next lesson`, `Skip school` (new visitors start with the base school skipped; `Reset school` replays from scratch), `Reset school`.
- **Snapshots (isolate before a public session):** `Save snapshot`, `Compare` (shows new nodes, removed nodes, verified count delta, dialect share, sentence count delta), and `Restore`.

### 2.7 Section 5: Chat (Local RAG + Optional Wikipedia/Web/Reddit Search)
- Answers from `./corpus/chat_en.json`, `./corpus/defs_en.json`, user-taught sentences, and optionally local documents (`./corpus/docs_en.json`) via `DocIndex` / `ragAnswer`.
- **Priority rule:** What people taught the model (`topic:<word>`) beats local documents.
- **Questions are not facts:** Inputs ending in `?` or starting with interrogative/request words (`what`, `who`, `whom`, `how`, `why`, `when`, `where`, `which`, `do`, `does`, `did`, `is`, `are`, `can`, `could`, `tell`, `explain`, `show`, `describe`) are not stored as taught sentences.
- **Controls:** text input, `Send`, checkbox `use documents (RAG)` (on by default), opt-in checkbox `ask the web when no document answers` (sends questions to Wikipedia via `/api/search` only when no local document answers), `Search web`, `Search Reddit`.
- **Command prefixes:** `search reddit <q>` / `reddit <q>`, `search wiki <q>` / `wiki <q>` / `wikipedia <q>`, `search web <q>` / `search <q>` / `google <q>` / `web <q>`.
- **Temporary web RAG:** Web results are labeled `web sources (not verified, temporary)` with links and match percentages; nothing is learned unless the user explicitly clicks `Remember this (to quarantine)`.

### 2.8 Section 6: Map of Table Neurons & Inner Voice (Quarantine)
- **Canvas map (`#cv`, `640×320`)** drawn with `drawChristmasTreeMap` and **coherence chart (`#cc`, `640×90`)** showing base share (cyan) vs. dialect weight (amber) and the dotted budget line (`CFG.budget * 100%`).
- **Color coding:**
  - `cyan` (`#3ec6e0`) = verified / base
  - `green` (`#5fd068`) = parse OK + high resonance
  - `amber` (`#f0a830`) = quarantine (small budget)
  - `magenta` (`#d85ae8`) = just promoted / fixed
  - `red` (`#f04b4b`) = parse FAIL / loop penalty / voice reject
  - `gray` (`#7a7a7a`) = close to TTL
- **Controls:** click a node on the canvas to select it, `Accept node`, `Reject node`, `Reset`, `Run inner voice now`, checkbox `auto (every 4 s)` (runs idle ticks while tab is open and dialect share `< CFG.budget` and `nodes.size <= 150`), checkbox `Tree Glow` (off = flat diagnostic view with max contrast and state names).
- **Journal (`#nj`):** logs `[turn N] new in quarantine`, blocked words when budget is full, `[3 votes]` decisions (`votesText`, `yes/3`, `shape`), `[trial N]` inner-loop actions (`parse`, `res`, `nov`, `fit`, `action`, `w_eff`, auto variants / `LOOP`), idle ticks, and snapshot events.

### 2.9 URL Hash Modes, Local Storage Keys & Optional Server API

| Type | Identifier | Behavior |
| :--- | :--- | :--- |
| URL Hash | `#replay` | Auto-starts the static replay (`corpus/replay_en.json`). |
| URL Hash | `#replay-end` | Fast-forwards the static replay to the final step. |
| URL Hash | `#record` | Dev recorder: runs fixed `SCRIPT` on real engines and outputs JSON into hidden `<pre id="rec">`. |
| URL Hash | `#map-demo` | Seeds school + runs fixed chat demo + accepts `"gardner"`. |
| URL Hash | `#rag-demo` | Seeds school + runs 5 local RAG queries (`cpu`, `backup`, `router`, `football`, `hey`). |
| URL Hash | `#web-demo` | Seeds school + polls server + runs Wikipedia search demo. |
| `localStorage` | `logical-tables-morph-en-v1` | Persists `MorphLM` weights. |
| `localStorage` | `logical-tables-neurons-v1` | Persists `NeuronStore` state and coherence history. |
| `localStorage` | `logical-tables-chat-v1` | Persists user-taught chat sentences. |
| `localStorage` | `logical-tables-school-v1` | Persists `Curriculum` progress. |
| `localStorage` | `logical-tables-snapshot-v1` | Persists the saved pre-session snapshot. |
| Optional API | `GET /api/state` | Polled every `10 s` to display shared server node count, verified count, dialect share, and idle ticks. |
| Optional API | `POST /api/say` | Mirrors user chat messages to the shared quarantine when server is online. |
| Optional API | `POST /api/search` | Executes `web` / `wiki` / `reddit` search (`{ q, source, learn: false }`). |

### 2.10 Running the Interactive Lab Locally
Because `index.html` uses ES modules and relative `fetch()` calls, serve it over HTTP (do not open via `file://`):
```bash
# Static preview (no web search / shared server)
python -m http.server 8000
# then open http://localhost:8000/

# Or with optional Node server (enables /api/state, /api/say, /api/search)
node server.js

```

---

## 3. Research Report: Hybridizing Deterministic Tables and Compact Neural Language Models

### 3.1 Abstract & Core Conclusion

We investigate a practical architectural question for local, resource-constrained AI systems: **where does the real boundary lie between deterministic hash/binary tables and continuous neural layers?** Starting from **HashLex** (a pure table-based language/logic playground implemented in JS and Rust across Stages 0–21), we adapt **`LiquidAI/LFM3-1.7B`** (24 hybrid `conv` / `sliding_attention` / `full_attention` layers) into **`LFM3-1.7B-HashLex`** on a consumer GPU (AMD Radeon RX 9070 XT, BF16, ~3.15 GB VRAM).

Our study produces both strong **positive results** and an informative **negative result**:

* **Physical layer pruning + micro-healing:** Removing the two most redundant original layers (`[18, 20]`, KL divergence `0.0498` and `0.0791`) reduces the model from 24 to 22 layers (`-115.4M` params, `3297.5 MB -> 3077.3 MB`), healed in `15.2 s` via pure-PyTorch LoRA (`loss: 1.7356 -> 0.1368`).
* **Tier 0 deterministic acceleration (`0` GPU):** Combining a safe recursive-descent unit-aware math evaluator (`mathctx`), subject-position dictionary definitions (`defs_en.json`), a grounded exact-match cache, a zero-tokenizer `BytePatchKB` typo fallback, and a **5-byte (40-bit) binary-indexed Controlled Link Graph** (`max_links = 5`, `max_hops = 1`, staging quarantine) achieves **`0.03–0.30 ms`** latency with **`100.0%` accuracy** on arithmetic, unit-mismatch traps, definitions, and cache hits.
* **Tier 0.5 local SQLite FTS5 knowledge base:** A pure-stdlib dual FTS5 index (`porter` + `trigram` + BM25 + RRF) paired with source-aware whole-word guards eliminated cache-to-FTS5 self-pollution, cutting adversarial false positives from **`63/554 (11.4%)` to `0/140 (0.0%)`**.
* **BLT-lite entropy-guided stopping:** Stopping ungrounded high-entropy spirals via real per-token Shannon entropy (`H_t`) reduced worst-case GPU latency from **`49.42 s` to `2.62 s`** (`18.9×` speedup) and lifted average throughput from **`17.98` to `41.22 tok/s`**.
* **30-minute endurance stability:** `1,664` consecutive turns (`139` rounds, 11 categories) completed with **`0` errors, `0` repeat loops, `0` empty drafts**, and flat VRAM (`3077.3 -> 3153.3 MB`, zero leak).
* **Contextual verification (`15/15 PASS`):** Multi-turn session memory (capped at 3 clean turns) with pronoun anchoring, Tier 0 typo lookup, and 5-byte graph lookup resolved all follow-up dialogues in `0.1–0.3 ms` with `0/6` adversarial false positives.
* **Negative result — Binary-table layer replacement:** Temporarily replacing the highest-cosine remaining layer (`L16`, `sliding_attention`, `cos = 0.86615`) with an untrained 10-bit SimHash binary residual table (`267/1,024` active buckets) triggered our stop rule immediately (`delta_ABSTAIN = +4 / +20.0%`, `H_mean: 1.528 -> 1.898`, `ACCEPT: 8 -> 4` at `alpha = 1.0`, latency `22.27 s -> 70.25 s`, and factual collapse: `"Water is a liquid, not water."` on `"How many bits are in one byte?"`).

**Core conclusion:** Untrained binary/hash tables **cannot** replace continuous high-dimensional neural layers without collapsing coherence—even in the most redundant surviving layer. Placed in **Tier 0** alongside an intact 22-layer neural backbone, however, they deliver orders-of-magnitude latency gains, deterministic safety, and zero hallucinations.

### 3.2 Motivation & Problem Statement

1. **Pure table-based models (`HashLex`, Stages 0–21):** Deterministic prefix/mask tables, unit-aware parsers (`mathctx`), 3-vote morphology judges, and dual JS/Rust ports offer exact reproducibility, `0` hallucinations, and microsecond-level lookup. Yet they **cannot compose novel open-ended prose** or answer questions outside their explicit corpus.
2. **Compact 1.7B neural LLMs (`LiquidAI/LFM3-1.7B`):** Small neural models write fluent English and basic code, yet struggle with:
* **Unit & arithmetic traps** (e.g., `5 kg + 20 °C in liters`, `2 GB - 4 seconds`, `2 GB + 512 MB`),
* **Fabricated entities & authority traps** (e.g., *1934 Intergalactic Ping-Pong Final on Europa*, *RFC-99999*, *Dr. Kaelen Vance*),
* **Broken structured output** (unclosed/malformed ````json` blocks),
* **Context-blindness & latency spirals** (long low-confidence rambles consuming tens of seconds).



**Research Question:** *Given a compact hybrid LLM (`LFM3-1.7B`), where is the empirically optimal boundary between discrete binary/hash tables (Tier 0 / Tier 0.5) and continuous neural layers (Tier 1), and how effectively can a calibrated 3-vote self-verification loop (Tier 2) govern both?*

### 3.3 System Architecture (4-Stage Pipeline)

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

### 3.4 Hardware, Software Stack & Documented Runtime Pitfalls

* **GPU:** AMD Radeon RX 9070 XT (ROCm)
* **Runtime:** Python 3.12, `torch 2.12.0+rocm7.14.0`, `transformers 5.27.1`, `safetensors 0.8.0`, SQLite `3.54.1` (FTS5 with `porter` + `trigram` tokenizers, zero external dependencies)
* **Base model (read-only):** `LiquidAI/LFM3-1.7B` (24 layers, `hidden_size=2048`, `vocab_size=128000`, tied embeddings)
* **Adapted model:** `LFM3-1.7B-HashLex` (22 layers, `3077.3 MB` weights, `~3.15 GB` VRAM steady state)
* **Pitfall 1 — KV-cache corruption under ROCm / `transformers 5.27.1`:** Running `LFM3-1.7B` with `use_cache=True` corrupted greedy decoding into `'The random######...'`. Setting `use_cache=False` with `dtype=torch.bfloat16` and `attn_implementation="eager"` produced clean output at `~41 tok/s` (`~3.15 GB` VRAM).
* **Pitfall 2 — Auto-enabled kernels missing `triton`:** Calling `model.train()` on Windows ROCm attempted to load `liger-kernels` (`ModuleNotFoundError: triton`). Resolved with `use_kernels=False` in `from_pretrained()` and `nn.Module.train(model, True)`.

### 3.5 Physical Layer Pruning & LoRA Micro-Healing (24 → 22 Layers)

Single-layer redundancy scan (`exp_lfm_layer_scan.py` → `exp_lfm_layer_scan.json`) across all 24 original layers on 3 anchor prompts (`cpu` definition, `alphabet`, `greeting`):

| Original Index | Layer Type | `mlp_kl` | `layer_kl` | `top1_keep` | Decision |
| --- | --- | --- | --- | --- | --- |
| **`20`** | `sliding_attention` | `0.03649` | **`0.04980`** | `3/3` | **Physically pruned** |
| **`18`** | `full_attention` | `0.04170` | **`0.07910`** | `3/3` | **Physically pruned** |
| `9` | `conv` | `0.06191` | `0.13442` | `2/3` | Kept |
| `15` | `conv` | `0.09438` | `0.15516` | `3/3` | Kept |
| `12` | `sliding_attention` | `0.28988` | `0.27658` | `3/3` | Kept |

* Early layers (`L0`: `layer_kl = 5.13142`, `top1_keep = 0/3`; `L4`: `layer_kl = 3.45354`; `L3`: `layer_kl = 2.59363`) anchor token projections and cannot be touched.
* **Physical removal:** Original layers `[18, 20]` removed from `config.json` and `model.safetensors`, remapped to `0..21`. `-115.4M` parameters; `3297.5 MB` → `3077.3 MB`.
* **LoRA micro-healing:** Pure-PyTorch LoRA (`r = 8`, `alpha = 16`) on renumbered layers `16..21` for `150` AdamW steps (`15.2 s` total on RX 9070 XT). Loss fell `1.7356` → `0.1368` (`avg10`), merged cleanly back into BF16 weights.

### 3.6 Tier 0 Deterministic Acceleration & Controlled-Chaos Graph

#### Safe Recursive-Descent Unit Math (`hashlex_voice.py`)

* **Supported dimensions & units:** money (`lei`), data (`MB`, `GB`), time (`s`/`sec`/`second`/`seconds`, `min`/`minute`/`minutes`, `h`/`hour`/`hours`, `zile`, `luni`), length (`m`, `cm`, `km`), area (`m2`), mass (`g`, `kg`), volume (`l`, `liter`, `liters`), temperature (`C`, `celsius`).
* **Word-operator & byte-level hygiene:** `_clean_unicode_bytes()` strips `\u200b`, `\ufeff`, replaces `\u00a0`, normalizes Unicode dashes (`–`, `—`, `−`). `_normalize_math_text()` maps `plus`, `minus`, `times`, `ori`, `divided by`, `impartit la`, `degrees Celsius`, and `°C -> C`. Negative lookahead `(?!\w)` prevents partial-word unit leaks (`10 monkeys` never matches `10 m`).
* **Examples (`0` GPU, `0.05–0.30 ms`):** `what is 25 * 48?` → `1200`; `what is 2 GB + 512 MB?` → `2.5 GB`; `\u200b5kg+20°C` → `REJECT: unit_mismatch (kg + C)`; `how many minutes are inside 2 GB minus 4 seconds?` → `REJECT: unit_mismatch (GB - seconds)`.

#### 5-Byte (40-Bit) Binary Index & Controlled-Chaos Link Graph (`hashlex_graph.py`)

* Exact 5-byte binary keys (`40 bits`): `prefix5(term)` and `hash40(term)` (FNV-1a 64-bit masked to 40 bits, big-endian) paired with raw-text collision verification.
* Hard cap `max_links = 5` live edges per node with lowest-weight eviction.
* Typed edges only: `alias`, `unit`, `part_of`, `requires`, `same_doc`, `property`.
* Bounded depth `max_hops = 1`; dynamic candidates enter `links_pending` (staging quarantine) and promote only after `>= 2` clean confirmations.
* Unit verification (`exp_lfm_graph_5byte.json`): `len == 5` bytes, `max_links = 5` eviction (`12` → top `5`), promotion on 2nd confirmation, `0` collisions, `0/6` adversarial false positives, **`0.0601 ms`** avg latency over `1,000` queries.

#### Pure-Python Byte-Patch Prototype (`byte_patch_hashlex.py`)

* Tokenizer-free prototype on raw UTF-8 bytes (`0..255`), `ByteEntropyModel(order=4)` trained on `9,670` bytes (`27.75 ms`), entropy threshold `2.6` bits:

| Text Type | Bytes | Patches | `bytes / patch` | Behavior |
| --- | --- | --- | --- | --- |
| Clean English | `64` | `8` | **`8.00`** | Long coarse patches on predictable prose |
| Typo-ridden English | `57` | `9` | `6.33` | Tighter cuts around unexpected character jumps |
| Hybrid RO/EN | `52` | `12` | `4.33` | Smaller patches across language/morphology shifts |
| Python code | `56` | `19` | **`2.95`** | Fine-grained patches on high-entropy syntax |

* Zero-tokenizer lookup over `defs_en.json` improved **`7/10 (70.0%)` → `9/10 (90.0%)`** (`0.54–0.91 ms`; only `msuic` missed at `0.214`). Integrated into Tier 0 as `lookup:bytepatch` (threshold `>= 0.44`): **`4/4` typo hits (`0.2–0.3 ms` warm)** and **`0/6` adversarial false positives**.

### 3.7 Tier 0.5 Local SQLite FTS5 Knowledge Base (`hashlex_kb.py`)

* Pure Python stdlib `sqlite3`: `docs_porter` (`porter unicode61`) + `docs_trigram` (`trigram`), fused via Reciprocal Rank Fusion (`1 / (60 + rank)`), capped at `max_chars = 360`.
* **Anti-pollution fixes:** removed `cache` from FTS5 completely (`DELETE FROM docs WHERE source = 'cache'`), enforced whole-word `\bterm\b` matching, required `>= 2` matches (up to 4 terms) or `>= 3` (≥ 5 terms) with coverage `>= 0.35` for `defs`, and `>= 2` exact matches with technical synonyms (`kb > defs`).
* **Result:** adversarial false positives dropped **`63/554 (11.4%)` → `0/140 (0.0%)`** (strict verify soak) and **`1/118 (0.8%)`** (tuned soak, single on-topic hit).

### 3.8 Tier 2 Native 3-Vote Inner Voice & BLT-lite Entropy Control

* **Vote 1 (`form`):** repeat-loop detection, fenced ````json` check via `json.loads()`, CV consonant-cluster morphology, 2–5 char ALL-CAPS acronym skip, lowercase dedup.
* **Vote 2 (`confidence`):** real token probabilities (`mean_p`, `min_p`); `B3` low-confidence `ABSTAIN` (`rules == "~" and mean_p < 0.65 and min_p < 0.15`, relaxed to `0.40 / 0.04` on creative prompts); `lazy_trigger` allows at most 1 blind self-critique retry with `anti_double_down` (`min_p >= 0.18`).
* **Vote 3 (`rules`):** `mathctx` unit rules + subject-position `defs_en.json` matching with `(?<![-\w])`. Novel words enter `quarantine.json` (`< 0.3`) only after final `ACCEPT`.
* **BLT-lite stopping (`modeling_lfm3.py`):** `H_t = -Σ p log₂(p)`; `gpu` route `streak_thresh = 2.8` (`12` tok after `24`), `roll_thresh = 2.55` (window `24` after `48`); `kb+gpu` route `streak_thresh = 3.2` (`14` tok after `32`), `roll_thresh = 2.9` (window `24` after `56`). Cut `kb_grounded ABSTAIN` **`17/35 (48.6%)` → `0/30 (0.0%)`**, lifted `factual ACCEPT` **`67.1%` → `76.7%`**, and kept `gpu max_ms` at **`2.62 s`** (`18.9×` faster than `49.4 s`).

### 3.9 Empirical Evaluation & Endurance Benchmarks

#### Soak & Tuning Progression (AMD Radeon RX 9070 XT)

| Metric | 30m Baseline Soak | 3m Verify (Strict FTS5 + H=2.2) | **3m Tuned (Synonyms + H=2.8/3.2)** |
| --- | --- | --- | --- |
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

#### Contextual & Tier 0 Verification (`exp_lfm_contextual_test.json`) — `15/15 PASS`

| Test | Verdict / Path | Latency | Result |
| --- | --- | --- | --- |
| `'whut is hashlx?'` | `LOOKUP` (`lookup:bytepatch`) | `8.00 ms` *(cold)* | `HashLex` definition |
| `'define comptuer'` / `'ce este wter?'` / `'what is a gppu?'` | `LOOKUP` (`lookup:bytepatch`) | **`0.30 ms`** | Exact definitions |
| `'\u200b5kg+20°C'` | `REJECT` (`lookup:mathctx`) | **`0.20 ms`** | `unit_mismatch (kg + C)` |
| **D1.T1** *Which graphics card runs LFM3-1.7B-HashLex?* | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `AMD Radeon RX 9070 XT GPU` |
| **D1.T2** *How many layers does it have?* (`hist=1`) | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `22 layers (pruned 18 and 20)` |
| **D2.T1** *What is HashLex?* | `LOOKUP` (`lookup:defs`) | **`0.10 ms`** | `HashLex` definition |
| **D2.T2** *How many votes does its inner voice use?* (`hist=1`) | `LOOKUP` (`lookup:graph`) | **`0.30 ms`** | `3-vote gate: form, confidence, rules` |
| 6 adversarial guards | **`6/6 OK` (`0/6` FP)** | `gpu` (`kb=0`) | Zero Tier 0/0.5 contamination |

### 3.10 Negative Result: Binary-Table Layer Replacement Ablation

| Layer (of 22) | Type | `mean_cos` | `||delta|| ± std` | `rel_delta` | Role |
| --- | --- | --- | --- | --- | --- |
| **`L16`** | **`sliding_attention`** | **`0.86615`** | `2.592 ± 0.248` | `0.5588` | **Wave 1 candidate (tested)** |
| `L17` | `conv` | `0.84362` | `3.090 ± 0.414` | `0.5936` | Wave 2 candidate (skipped) |
| `L15` | `conv` | `0.84131` | `2.540 ± 0.233` | `0.5957` | — |
| `L20` | `full_attention` | `0.84067` | `5.708 ± 0.676` | `0.6293` | — |
| `L09` | `conv` | `0.83366` | `1.254 ± 0.169` | `0.6727` | — |
| `L08` | `sliding_attention` | `0.82864` | `1.066 ± 0.135` | `0.6393` | — |

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `mean_p` | `min_p` | `H_mean` | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`baseline`** *(22 neural layers)* | `8` | `6` | `6` | `6` | `0.756` | `0.313` | `1.528` | `22.27 s` |
| `L16_binary_a05` *(delta-gate `0.5`)* | `9` | **`10` (`+4`)** | `1` | `1` | `0.709` | `0.262` | **`1.898`** | `16.53 s` |
| `L16_binary_a10` *(full binary `1.0`)* | **`4`** | **`12` (`+6`)** | `4` | `4` | `0.699` | `0.245` | **`1.900`** | **`70.25 s`** |
| `L16_skip_a00` *(identity skip `0.0`)* | `8` | **`11` (`+5`)** | `1` | `1` | `0.713` | `0.239` | `1.871` | `20.99 s` |

Stop Rule triggered at `+20.0%` `ABSTAIN` (`+4` on `L16_binary_a05`), with factual collapse (`"Water is a liquid, not water."` on `"How many bits are in one byte?"`) and `3.15×` slowdown at `alpha = 1.0`.

### 3.11 Follow-Up: 5-Bit Activations vs. 5-Bit Per-Group Weights + JSON Refiner

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `rep_json` | `mean_p` | `min_p` | `H_mean` | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *Previous BF16 baseline (no JSON refiner)* | *`8`* | *`6`* | *`6`* | *`6`* | *`0`* | *`0.756`* | *`0.313`* | *`1.528`* | *`22.27 s`* |
| **`baseline_bf16` (+ JSON refiner)** | **`12`** | `6` | **`2`** | **`2`** | **`4`** | **`0.756`** | **`0.313`** | **`1.528`** | `26.57 s` |
| `act_5bit_naive_L16` *(uniform, no scale)* | **`6`** | **`12`** | `2` | `2` | `0` | **`0.452`** | **`0.129`** | **`5.345`** | `13.48 s` |
| `act_5bit_absmax_L16` *(per-token scale)* | `11` | `6` | `3` | `3` | `3` | `0.733` | `0.290` | `1.674` | `27.12 s` |
| `weight_5bit_g128_L16` *(PTQ `g=128`)* | `13` | `5` | `2` | `2` | `4` | `0.763` | `0.326` | `1.484` | `41.07 s` |
| **`weight_5bit_g128_L10_17`** *(8 layers PTQ)* | **`11`** | **`6`** | **`3`** | **`2`** | **`4`** | **`0.755`** | **`0.328`** | **`1.469`** | **`18.75 s`** |

### 3.12 Limitations & Future Work

1. Small-model extraction weakness on conflicting self-identity priors (`D1.T1`).
2. Entropy calibration tradeoff (`2.2 -> 2.8` bits eliminated false abstentions on `kb_grounded`, but let more fluent ungrounded adversarial answers pass).
3. `use_cache=False` ceiling due to current ROCm / `transformers 5.27.1` KV-cache bug.
4. Static English-centric synonyms and CV morphology table.
5. Negative result applies strictly to *untrained* SimHash table replacement, not QAT 1-bit/1.58-bit weight quantization.

### 3.13 Reproducibility & Repository Index

| File | Purpose |
| --- | --- |
| `index.html` | Interactive browser lab (6 modules, static replay, inspector, `localStorage`, optional server API) |
| `research.md` | Full experimental research report |
| `build_lfm3_hashlex.py` | Materializes the 22-layer copy with embedded `hashlex_graph.py`, `hashlex_kb.py`, `hashlex_voice.py`, and patched `modeling_lfm3.py` |
| `heal_lfm3_hashlex.py` | Pure-PyTorch LoRA micro-healing (150 steps on layers `16..21`) |
| `lfm3_chat_server.py` / `start_lfm3_hashlex.bat` | Localhost dark-mode chat UI with badges, quarantine panel, entropy/graph trace, and 3-turn session history |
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

### Key Takeaway

> *Do not force discrete hash tables to pretend to be continuous neural layers. Keep binary/hash tables, controlled graphs, unit solvers, and FTS5 indexes in **Tier 0 / Tier 0.5**—where they execute in `< 1 ms` with `100%` determinism—and let the intact neural backbone in **Tier 1** handle open-ended synthesis under the calibrated **Tier 2** 3-vote gate.*

---

## 4. Citation & Attribution

If you use this repository, the interactive lab (`index.html`), the research report (`research.md`), its benchmarks, or its negative binary-table ablation findings in a video, article, paper, or derivative project, please credit the original repository:

```bibtex
@techreport{stelian_2026_hashlex_lfm3_lab,
  author  = {Ionuț-Constantin Stelian (jonny199292)},
  title   = {Hybridizing Deterministic Tables and Compact Neural Language Models: Interactive Lab, Tier 0 Symbolic Acceleration, Controlled Associative Graphs, 3-Vote Self-Verification, Entropy-Guided Stopping, and Negative Results on Binary-Table Layer Replacement},
  year    = {2026},
  url     = {[https://github.com/jonny199292/HashLex](https://github.com/jonny199292/HashLex)},
  license = {MIT}
}

```



> **Ionuț-Constantin Stelian (`jonny199292`)**, *Hybridizing Deterministic Tables and Compact Neural Language Models (HashLex & LFM3-1.7B-HashLex)*, 2026 — https://github.com/jonny199292/HashLex (MIT)
>
Copyright (c) 2026 Ionuț-Constantin Stelian (jonny199292)

This project—including `index.html`, all code, benchmark artifacts, and `research.md`—is licensed under the **MIT License**. See the [LICENSE](https://www.google.com/search?q=LICENSE) file for the full text.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

