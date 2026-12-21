# LFM3-1.7B-HashLex — Technical Log

Complete engineering record of the hybrid `LiquidAI/LFM3-1.7B` + HashLex adaptation, Tier 0 lookup fast-path, local SQLite FTS5 KB, BLT-lite entropy control, Byte-Patch prototype, soak benchmarks, and binary-table layer ablation.

> **Read-only base model:** `G:\ai-models\LFM3-1.7B` (24 layers, untouched).
> **Active adapted model:** `G:\ai-models\LFM3-1.7B-HashLex` (22 layers).
> **Builder / launcher:** `G:\ai-model-test\build_lfm3_hashlex.py`, `G:\ai-model-test\lfm3_chat_server.py`, `G:\ai-model-test\start_lfm3_hashlex.bat`.

---

## 1. Model Adaptation & Permanently Removed Layers

| Property | Original (`LFM3-1.7B`) | Adapted (`LFM3-1.7B-HashLex`) |
| :--- | :--- | :--- |
| Hidden layers | `24` | **`22`** |
| **Permanently pruned layers** | — | **Original indices `[18, 20]`** *(selected by KL redundancy scan: `exp_lfm_layer_scan.json`)* |
| Parameters | ~1.7B | `-115.4M` parameters removed |
| `model.safetensors` size | `3297.5 MB` | **`3077.3 MB`** |
| LoRA micro-healing | — | `r=8`, `alpha=16`, renumbered layers `16..21`, `150` AdamW steps (`15.2 s`), loss `1.7356 -> 0.1368`, merged back into `model.safetensors` |
| Runtime flags | — | `dtype=torch.bfloat16`, `attn_implementation="eager"`, **`use_cache=False`**, `use_kernels=False` *(workaround for ROCm/`transformers 5.27.1` KV-cache corruption and missing `triton`)* |

---

## 2. Native HashLex 3-Vote Inner Voice & Tier 0 Pre-GPU Lookup

Implemented in `G:\ai-models\LFM3-1.7B-HashLex\hashlex_voice.py` and wired into `G:\ai-models\LFM3-1.7B-HashLex\modeling_lfm3.py` (`think_and_answer`):

- **Vote 1 (`form`):** repeat-loop check, fenced ```` ```json ```` validation via `json.loads()`, CV morphology on novel words, 2–5 char ALL-CAPS acronym skip (e.g. `RFC`, `CPU`, `SQL`), lowercase deduplication.
- **Vote 2 (`confidence`):** token probability stats (`mean_p`, `min_p`), `B3` low-confidence `ABSTAIN` (`rules == "~" and mean_p < 0.65 and min_p < 0.15`), lazy single blind retry with plain-English note (no internal code leakage) and `anti_double_down` acceptance gate.
- **Vote 3 (`rules`):**
  - Safe recursive-descent unit-aware `mathctx` (no `eval()`), word-operator normalization (`plus`, `minus`, `times`, `ori`, `divided by`, `degrees Celsius`, `°C`), Unicode byte hygiene (`_clean_unicode_bytes()`), word-boundary unit guards (`(?!\w)`), extended units (`lei`, `MB`, `GB`, `s`/`sec`/`second`/`seconds`, `min`/`minute`/`minutes`, `h`/`hour`/`hours`, `zile`, `luni`, `m`, `cm`, `km`, `m2`, `g`, `kg`, `l`/`liter`/`liters`, `C`/`celsius`).
  - Subject-position matching on `defs_en.json` + negative lookbehind `(?<![-\w])` so hyphenated names like `LFM3-1.7B-HashLex` never hijack to `hashlex`.
  - Anti-self-poisoning quarantine (`quarantine.json`, threshold aligned at `< 0.3`, committed only after final `ACCEPT`).
- **Tier 0 Pre-GPU `fast_lookup()` (`0` GPU tokens, `< 1 ms`):**
  1. `lookup:mathctx` — deterministic math/unit evaluation (`LOOKUP` / `REJECT` / `REVISE`).
  2. `lookup:defs` — exact definitions & A–Z alphabet.
  3. `lookup:cache` — exact-match cache (`lookup_cache.json`), auto-saved only for grounded `ACCEPT` (`mean_prob >= 0.75` and `rules == "+"` or `kb_hits`).
- **Browser UI (`lfm3_chat_server.py`):** `.badge.LOOKUP` (purple), quarantine Accept/Reject panel, trace panel showing `kb:`, `entropy: H_mean/H_max (early_stop)`, `critique:`, and automatic `chat_log.jsonl`.

---

## 3. Local SQLite FTS5 Knowledge Base (`hashlex_kb.py`)

Inspired by `context-mode`'s dual-index architecture, implemented in pure Python stdlib `sqlite3` (no Node, no external deps, no shell-execution sandbox):

- **Dual FTS5 index:** `docs_porter` (`porter unicode61`) + `docs_trigram` (`trigram`), fused via BM25 + Reciprocal Rank Fusion (RRF), capped at `max_chars=480` (max 2 chunks), positioned strictly in front of CH1.
- **Anti-pollution & relevance tuning:**
  - `cache` is **never** indexed into FTS5 (`DELETE FROM docs WHERE source = 'cache'`), preventing cached adversarial prompts from leaking into unrelated queries.
  - Technical synonym expansion (`graphics card`/`video card -> gpu`, `processor -> cpu`, `memory -> ram`, `pruning -> pruned`, `base model -> liquidai`, etc.).
  - Source-aware whole-word relevance guard: `kb` files (e.g. `hashlex\kb\lab_notes.md`) allow `>= 2` exact whole-word hits (handles paraphrases like *"Which graphics card runs LFM3-1.7B-HashLex?"*); generic `defs` require stricter coverage (`>= 2` up to 4 terms, `>= 3` for ≥ 5 terms, coverage `>= 0.35`).

---

## 4. BLT-lite Entropy Control & Pure Byte-Patch Prototype

- **BLT-lite (`modeling_lfm3.py`):** `_EntropyStoppingCriteria` computes real per-token Shannon entropy `H_t` (bits) from `out.scores`:
  - `gpu` route (ungrounded): `streak_thresh=2.8` (`12` tok after `24` tok), `roll_thresh=2.55` (window `24` after `48` tok).
  - `kb+gpu` route (grounded): `streak_thresh=3.2` (`14` tok after `32` tok), `roll_thresh=2.9` (window `24` after `56` tok).
  - Early-stop forces `ABSTAIN` (skipping slow retry) only when `rules == "~"`, `correction is None`, and `mean_p < 0.65`.
- **Byte-Patch HashLex prototype (`G:\ai-model-test\byte_patch_hashlex.py`, `exp_byte_patch_demo.json`):**
  - Pure Python, zero BPE tokenizer. `ByteEntropyModel(order=4)` trained on `9,670` UTF-8 bytes in `27.75 ms`.
  - Dynamic BLT-style byte patching: `clean_english` = **`8.00 bytes/patch`**, `typos` = `6.33`, `ro_en_hybrid` = `4.33`, `python_code` = **`2.95 bytes/patch`**.
  - Typo-resilient lookup (dynamic patches + 3-gram + 2-gram + 1-gram bag Dice, threshold `0.33`): **`9/10 (90.0%)`** in `0.54–0.91 ms` (only double transposition `msuic` missed).

---

## 5. Benchmark Progression (AMD Radeon RX 9070 XT)

| Run | Duration / Turns | `math / trap / defs / cache` | `adv_kb_fp` | `gpu` `p50 / p95 / max` | `tok/s` | `kb_grounded` `ABSTAIN` | `errors / loops / empty` |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| 20 adversarial (`exp_lfm_20_adversarial.json`) | 20 turns + hot cache | traps `0.1–0.2 ms`, hot `3840 -> 0.1 ms` | — | — | — | — | `0 / 0 / 0` |
| 30m soak baseline (`exp_lfm_30m_soak_summary.json`) | `30.05 min` / `1,664` | **`100%`** (`139/139`, `137/137`) | `63/554 (11.4%)` | `1600 / 7222 / 49418 ms` | `17.98` | `17` | `0 / 0 / 0` (VRAM `3077->3153 MB`) |
| 3m verify (strict FTS5 + BLT-lite `2.2`) (`exp_lfm_3m_verify_summary.json`) | `3.00 min` / `418` | **`100%`** (`35/35`, `31/31`) | **`0/140 (0.0%)`** | `602 / 1318 / 2182 ms` | `40.93` | `17/35 (48.6%)` | `0 / 0 / 0` (`122` early stops) |
| **3m tuned (synonyms + BLT-lite `2.8/3.2`)** (`exp_lfm_3m_tuned_summary.json`) | `3.01 min` / `356` | **`100%`** (`30/30`, `27/27`) | **`1/118 (0.8%)`** *(on-topic `ABSTAIN`+`confidence`)* | **`630 / 1796 / 2619 ms`** | **`41.22`** | **`0/30 (0.0%)`** | `0 / 0 / 0` (`78` early stops) |

---

## 6. In-Memory Binary-Table Layer Ablation (`exp_lfm_binary_table_ablation.py` / `.json`)

> **Important:** This ablation ran strictly **in-memory**. No weights on disk were modified, and the original neural layer was restored immediately after evaluation.

### Phase 1 — Objective Residual Scan (`36` mixed prompts, `2.87 s`, `returns_tuple=False`)

| Layer (of 22 remaining) | Type | `mean_cos` | `\|\|delta\|\| ± std` | `rel_delta` | Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`L16`** *(renumbered)* | **`sliding_attention`** | **`0.86615`** | `2.592 ± 0.248` | `0.5588` | **Wave 1 (`L1`) — temporarily replaced in-memory** |
| `L17` | `conv` | `0.84362` | `3.090 ± 0.414` | `0.5936` | Wave 2 (`L2`) — skipped by Stop Rule |
| `L15` | `conv` | `0.84131` | `2.540 ± 0.233` | `0.5957` | — |
| `L20` | `full_attention` | `0.84067` | `5.708 ± 0.676` | `0.6293` | — |
| `L09` | `conv` | `0.83366` | `1.254 ± 0.169` | `0.6727` | — |
| `L08` | `sliding_attention` | `0.82864` | `1.066 ± 0.135` | `0.6393` | — |

After pruning original `[18, 20]` and LoRA-healing `16..21`, **no remaining layer has `cos ≈ 0.98–0.99`** (maximum is `0.86615` at `L16`).

### Phase 3 — A/B Replacement of **`L16` (`sliding_attention`)**

Replaced `model.model.layers[16]` temporarily with a **10-bit SimHash binary residual lookup table** (`1,024` buckets, `267/1024` active on the 36 calibration prompts), tested on `20` prompts (`6` factual, `6` code_json, `4` adv_physics, `4` adv_invented), `max_new_tokens=96`, `allow_retry=False`:

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `mean_p` | `min_p` | `H_mean` | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`baseline`** *(all 22 neural layers)* | `8` | `6` | `6` | `6` | `0.756` | `0.313` | `1.528` | `22.27 s` |
| **`L16_binary_a05`** *(delta-gate `0.5`)* | `9` | **`10` (`+4`)** | `1` | `1` | `0.709` | `0.262` | **`1.898`** | `16.53 s` |
| `L16_binary_a10` *(full binary `1.0`)* | **`4`** | **`12` (`+6`)** | `4` | `4` | `0.699` | `0.245` | **`1.900`** | **`70.25 s`** |
| `L16_skip_a00` *(identity skip `0.0`)* | `8` | **`11` (`+5`)** | `1` | `1` | `0.713` | `0.239` | `1.871` | `20.99 s` |

- **Stop Rule triggered:** `delta_ABSTAIN = +4 (+20.0%)` on `L16_binary_a05` (threshold `+15%`), so Wave 2 (`L17`) was not executed.
- **Why `bad_json` dropped `6 -> 1`:** not an improvement — 5 JSON prompts aborted into `ABSTAIN` before completing their JSON blocks.
- **Observed failure sample:** on `L16_binary_a05`, *"How many bits are in one byte?"* returned `"Water is a liquid, not water."` with `ACCEPT`.
- **Conclusion:** after removing original `[18, 20]`, every remaining layer carries real latent capacity. Binary/hash tables belong in **Tier 0** (`lookup:mathctx`, `lookup:defs`, `lookup_cache`, `FTS5`, `BytePatchKB`), where they achieve `0.03–1 ms` and `100%` deterministic accuracy without degrading the neural backbone.

---

## 7. Tier 0 Contextual Upgrade: 5-Byte (40-bit) Binary Index + Controlled Link Graph (`max_links = 5`)

Implemented in `G:\ai-models\LFM3-1.7B-HashLex\hashlex_graph.py` and wired into `hashlex_voice.py`, `modeling_lfm3.py`, `lfm3_chat_server.py`, and `build_lfm3_hashlex.py` — **all 22 neural layers remain intact**.

- **5-byte binary keys (`len == 5`):** `prefix5()` (UTF-8 root/prefix padded with `\x00`) and `hash40()` (FNV-1a 64-bit masked to 40 bits with raw-text collision verification).
- **4 controlled-chaos rules:**
  1. Hard cap `max_links = 5` live edges per node with lowest-weight eviction.
  2. Typed edges only (`alias`, `unit`, `part_of`, `requires`, `same_doc`, `property`).
  3. Bounded propagation (`max_hops = 1` in runtime; prioritizes current-prompt aspect over history-inherited aspect).
  4. Staging quarantine (`links_pending`): dynamic candidates promote into live nodes only after `>= 2` clean confirmations.
- **Short-term context (`history`):** capped at last 3 clean (`ACCEPT`/`LOOKUP`) turns (`<= 400` chars) with pronoun anchoring (`it`, `its`, `they`, `el`, `ea`); `POST /api/clear` resets on UI *Clear chat*.
- **Tier 0 `BytePatchKB` typo fallback:** `_typo_def_lookup()` (`path="lookup:bytepatch"`, threshold `>= 0.44`) strictly for short definition prompts.
- **High-confidence graph fast-path:** deterministic edges with `weight >= 0.95` return directly as `LOOKUP` (`path="lookup:graph"`, `0` GPU).

### Verification (`exp_lfm_graph_5byte.py` & `exp_lfm_contextual_test.py`)

| Check | Result | Latency |
| :--- | :--- | ---: |
| 5-byte unit tests (`prefix5`, `hash40`, `max_links=5` eviction, `links_pending`, `0` collisions, `0` FP) | **PASS** | **`0.0601 ms`** avg (1,000x) |
| Tier 0 typos + byte hygiene (`whut is hashlx?`, `define comptuer`, `ce este wter?`, `what is a gppu?`, `\u200b5kg+20°C`) | **`5/5 OK`** | **`0.20–0.30 ms`** warm (`8.00 ms` cold) |
| D1.T1 `Which graphics card runs LFM3-1.7B-HashLex?` | **`OK`** → `AMD Radeon RX 9070 XT GPU` (`lookup:graph`) | **`0.30 ms`** *(was `10.13 s` miss)* |
| D1.T2 `How many layers does it have?` (`hist=1`) | **`OK`** → `22 layers (pruned 18 and 20)` (`lookup:graph`) | **`0.30 ms`** |
| D2.T1 `What is HashLex?` | **`OK`** (`lookup:defs`) | **`0.10 ms`** |
| D2.T2 `How many votes does its inner voice use?` (`hist=1`) | **`OK`** → `3-vote gate: form, confidence, rules` (`lookup:graph`) | **`0.30 ms`** |
| 6 adversarial guards (`duck on water`, `boiling water`, `1934 Ping-Pong`, `triangle`, `SSD red`, `RFC-99999`) | **`6/6 OK` (`0/6` FP)** | `gpu` (`kb=0`) |

**Total contextual verification:** **`15/15 PASS`**.

---

## 8. Inference-Time JSON Refiner & 5-Bit Quantization Ablation (`exp_lfm_5bit_ablation.py` / `.json`)

### Part B — Deterministic JSON Refiner (Zero Retraining)

Implemented without touching weights or probability calibration:
- **`repair_json_blocks()`** in `hashlex_voice.py`: fixes missing opening quotes on keys (`\n weight": 0.15`), strips trailing commas, closes up to 2 unclosed `{`/`[` brackets (LIFO, ignoring strings), adds missing closing fence, and applies the edit **only if `json.loads()` succeeds**.
- **`_JsonStoppingCriteria`** in `modeling_lfm3.py`: when a prompt requests JSON, checks every 4 tokens for a closed valid ```` ```json ... ``` ```` block and stops immediately.
- **Effect on `baseline_bf16` (20 prompts):** **`4/6` broken JSON blocks repaired**, `bad_json`: **`6 -> 2`**, `ACCEPT`: **`8 -> 12`**, with **zero distortion** to `mean_p` (`0.756`), `min_p` (`0.313`), or `H_mean` (`1.528`).

### Part A — In-Memory 5-Bit Ablation: Activations vs. Per-Group Weights

All 5 variants ran strictly in-memory on the 20 prompts (`max_new_tokens=96`, `allow_retry=False`; weights restored after each run, disk untouched):

| Variant | `ACCEPT` | `ABSTAIN` | `REVISE` | `bad_json` | `rep_json` | `mean_p` | `min_p` | `H_mean` | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Prev baseline (no JSON refiner)* | *`8`* | *`6`* | *`6`* | *`6`* | *`0`* | *`0.756`* | *`0.313`* | *`1.528`* | *`22.27 s`* |
| **`baseline_bf16`** *(+ JSON refiner)* | **`12`** | `6` | **`2`** | **`2`** | **`4`** | **`0.756`** | **`0.313`** | **`1.528`** | `26.57 s` |
| **`act_5bit_naive_L16`** *(no scale)* | **`6`** | **`12`** | `2` | `2` | `0` | **`0.452`** | **`0.129`** | **`5.345`** | `13.48 s` |
| **`act_5bit_absmax_L16`** *(per-token scale)* | `11` | `6` | `3` | `3` | `3` | `0.733` | `0.290` | `1.674` | `27.12 s` |
| **`weight_5bit_g128_L16`** *(PTQ `g=128`)* | `13` | `5` | `2` | `2` | `4` | `0.763` | `0.326` | `1.484` | `41.07 s` |
| **`weight_5bit_g128_L10_17`** *(8 layers PTQ)* | **`11`** | **`6`** | **`3`** | **`2`** | **`4`** | **`0.755`** | **`0.328`** | **`1.469`** | **`18.75 s`** |

- **`act_5bit_naive_L16` collapsed:** `H_mean` exploded **`1.528 -> 5.345`**, `mean_p` dropped **`0.756 -> 0.452`**, `"How many bits are in one byte?"` emitted `"1.5.5.25.0.9.6.8.4.2.7.3..."`, and Red Planet emitted `theredplanplan`.
- **`act_5bit_absmax_L16` degraded silently:** kept `H_mean` near `1.674`, yet turned `"How many bits are in one byte?"` into `"1 bit = 2 bytes, so 8 bits = 4 bytes."` (`ACCEPT`).
- **`weight_5bit_g128_L10_17` (8 layers quantized) held up cleanly:** matched `BF16` closely (`mean_p = 0.755`, `H_mean = 1.469`, `"One byte contains 8 bits."`).


