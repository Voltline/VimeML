# Trilingual `vimeml-multi-v1` architecture, data, and training plan

> [Chinese version](../../zh-CN/multi/training/training-multi-v1-plan.md) · [Evaluation report](../reports/multi-v1-eval-20261206/report.md) · [Documentation index](../../index.md)

This document records the architecture, trilingual corpus construction, dual-vocabulary tokenizer design, mixture accounting, and training/distillation recipes for **`vimeml-multi-v1`** (Chinese / Japanese / English).

> [!NOTE]
> **Release and research status (2026-12-08):** After the 2026-12-06 offline `development` / `validation` evaluation, `multi-1b-32k` (`vimeml-multi-v1-1b`) and `multi-200m-32k-kd` (`vimeml-multi-v1-200m`, with a recorded cross-family Chinese colloquial deviation) completed single-use `test` / `blind` confirmation ([confirmation report](../reports/multi-v1-confirmation-20261208/report.md)) for desktop FP32 release in `Voltline/vimeml-multi-v1`; `multi-200m-32k` and `multi-1b-48k` remain research-only references.

---

## 1. Goals and design principles

1. **Single trilingual backbone across ZH / JA / EN:** Replace separate Chinese and Japanese desktop models with one `~1B` unified decoder covering Chinese pinyin conversion/reranking/prediction, Japanese kana conversion/reranking/prediction, English pure-LM next-word/prefix prediction, and natural mixed-script input (`ZH + EN`, `JA + EN`).
2. **Paired vocabulary comparison without token-budget skew (`32,768` vs `49,152`):** Both `1B` arms consume the **exact same raw documents and reading samples** in one epoch using the same mixture seed (`20261128`). Because higher subword compression gives the `48K` tokenizer fewer tokens for identical source text, `48K` is evaluated against `32K` on vocabulary-invariant metrics (same-text UTF-8 BPC/BPB, teacher-forced exact accuracy, and downstream IME `development` metrics) rather than equalizing optimizer step counts.
3. **200M companion line (`32,768` vocabulary):** Train an architectural `~200M` `32K` trilingual baseline from scratch on the same mixture and test `1B -> 200M` online logit distillation (`α = 0.5, T = 1.0`) for lighter deployment research.
4. **Deferred local latency scope:** Runtime latency and deployment footprint benchmarks on desktop/Apple targets are postponed until after offline development quality and vocabulary trade-offs are characterized.

---

## 2. Model architectures (`Arch2Decoder`)

All four models use the VimeML `Arch2Decoder` layout introduced in the [zh-800m arch2 plan](../../zh/training/training-zh-800m-arch2-plan.md) and its [1-D varlen path](../../zh/reports/zh-800m-arch2-speed-20261129/report.md): pre-norm RMSNorm (`norm_eps = 1e-5`), SwiGLU feed-forward blocks (`d_ff` aligned to 128), zero biases, tied input/output embeddings, RoPE ($`\theta = 10000.0`$), 4:1 GQA (`head_dim = 64`), per-head QK-RMSNorm, `dropout = 0.0`, `context_length = 512`, and `pack_length = 2048` with segment-isolated block-diagonal causal masking.

| Variant | Vocab $`V`$ | `d_model` | Layers `L` | Q / KV Heads | `d_ff` | Embedding Params | Non-Embedding Params | Total Params | Role |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | --- |
| `multi-1b-32k` | 32,768 | 2,048 | 22 | 32 / 8 | 5,504 | 67,108,864 | 974,746,368 | **1,041,855,232** | Primary 1B arm & KD teacher |
| `multi-1b-48k` | 49,152 | 2,048 | 22 | 32 / 8 | 5,504 | 100,663,296 | 974,746,368 | **1,075,409,664** | Paired 48K vocabulary comparison |
| `multi-200m-32k` | 32,768 | 1,024 | 15 | 16 / 4 | 2,816 | 33,554,432 | 169,116,544 | **202,670,976** | 200M CE baseline |
| `multi-200m-32k-kd` | 32,768 | 1,024 | 15 | 16 / 4 | 2,816 | 33,554,432 | 169,116,544 | **202,670,976** | `1B -> 200M` distilled continuation |

---

## 3. Dual trilingual SentencePiece tokenizers (`32K` vs `48K`)

Both SentencePiece Unigram tokenizers were trained with `seed = 20261128`, `character_coverage = 0.9995`, `seed_sentencepiece_size = 1000000`, `max_line_bytes = 8192`, byte fallback enabled, and the identical `2,400,000`-line / `234,278,966`-character trilingual sample (`sha256` `65d0c22e67fecbe11f101e74a5b619a0b2dbb2e958426681bd0dff1222bed870`), sampled at a `1:1:1` line ratio (`800,000` lines per language):

- **Chinese (`800,000` lines):** `zh_web` `750,000` lines (`48,296,998` chars) + `zh_colloq` `50,000` lines (`671,159` chars).
- **Japanese (`800,000` lines):** `ja_web` `580,000` lines (`24,901,255` chars) + `ja_colloq` `40,000` lines (`1,212,787` chars) + `ja_reading` `180,000` lines (`3,398,244` chars).
- **English (`800,000` lines):** `en_web` `800,000` lines (`155,798,523` chars).

### Control ID contract (`0..15`) and lossless invariants

- **IDs `0..15`:** `0 <pad>`, `1 <unk>`, `2 <bos>`, `3 <eos>`, `4 <CTX>`, `5 <ZH_PY>`, `6 <JA_KANA>`, `7 <OUT>`, `8..14 <RES_08..14>`, `15 "\n"`.
- **Mandatory piece coverage:** `256` raw byte pieces and all `181` single-character hiragana/katakana pieces so byte-fallback and kana-constrained decoding stay lossless.
- **Validation roundtrip:** `30,006 / 30,006` trilingual test strings decoded back identically (`0` skipped). Pure LM training windows omit any language-prefix token so mixed-script text forms a shared distribution.

| Tokenizer | Vocab | `tokenizer.model` SHA256 | ZH `tok/char` (`char/tok`) | JA `tok/char` (`char/tok`) | EN `tok/char` (`char/tok`) | Mixed `tok/char` (`char/tok`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `multi-unigram-32768` | 32,768 | `f723e6a5727b374a…03dab17e` | 0.6675 (1.4982) | 0.5492 (1.8208) | 0.2454 (4.0750) | 0.3049 (3.2800) |
| `multi-unigram-49152` | 49,152 | `75747028c121c9b9…633b011b` | 0.6333 (1.5791) | 0.5128 (1.9500) | 0.2338 (4.2777) | 0.2927 (3.4167) |

---

## 4. Trilingual corpora, contamination screening, and `ime-en-v1`

### 4.1 Chinese (`~50B` target, Simplified Chinese)

- **Web LM (`zh_web`):** Combines `export-r1` (`100%`) and deterministically hash-sampled `export-r2` (`60%`) FineWeb-2 `cmn_Hani` data (`Traditional-to-Simplified` conversion retained), taking paragraphs hash-disjoint (`58%`) from `zh_pinyin` synthesis (`42%`) to avoid paragraph-level overlap: `789,471,728` encoded sequences (`40.99B` tokens at `32K`; `780,658,770` / `38.93B` at `48K`).
- **Colloquial LM (`zh_colloq`):** Screened dialogue paragraphs (`11,030,717` sequences, `151.98M` tokens at `32K`). Because independent Chinese colloquial volume is small, repeats are capped by the planner (`6.0×` cap -> `911.87M` effective tokens at `32K`).
- **Joint pinyin reading (`zh_pinyin`):** `534,774,733` training samples (`288,817` validation), synthesized from the remaining `42%` hash partition of the same selected `export-r1 + 60% export-r2` pool using `kind_weights = {full=25, mixed=35, initials=30, error=10}` and `cs_rate = 0.12` (`7,496,195` training samples containing natural short ASCII anchors). Prompt format: `<CTX> left_context <ZH_PY> pinyin_keys <OUT> target_text <EOS>` (cross-entropy loss applied only after `<OUT>`).

### 4.2 Japanese (`~50B` target, no Simplified Chinese conversion)

- **Web LM (`ja_web`):** Combines existing `ja-gen-export-v1` (`22` FineWeb-2 `jpn_Jpan` shards, `OFFSET=4, STRIDE=8`) with non-overlapping `ja-gen-export-v2` (`22` shards, `OFFSET=0, STRIDE=8`; total `44 / 175` shards, with Traditional-to-Simplified conversion disabled). For `ja-gen-export-v2`, Stage A processed `51,213,753` raw documents, keeping `48,997,122` (`95.67%`), dropping review (`289,324`), cross-batch exact duplicates (`142`), spam hosts (`246,524`), spam farms (`1,492`), and `9,074` documents hitting a `12`-char anchor screen over `7` Japanese benchmark files (`2,812` messages), leaving `48,715,341` train (`58.01B` Han/kana chars) and `24,549` validation documents. Paragraphs in `ja_web` are hash-partitioned disjointly from reading synthesis (`50%` of `v1`; `52%` web vs `8%` reading on `v2`), yielding `1,356,501,788` sequences (`40.00B` tokens at `32K`; `1,328,928,180` / `37.26B` at `48K`).
- **Colloquial LM (`ja_colloq`):** Screened Japanese colloquial corpus (`22,689,776` sequences / `434.58M` tokens at `32K`), repeated `3.38×` (`1.47B` effective tokens at `32K`).
- **Joint kana reading (`ja_kana`):** Merges existing `v1` kana samples (`503,271,452` rows across `851` parts) with newly built `v2` samples (`82,339,103` train / `42,449` val rows, including `3,824,093` natural code-switching samples, `span:sentence = 3:2`, `cs_rate = 0.35`, following the Sudachi/UniDic + `configs/ja/ja-reading-table.tsv` agreement & typed-reading rules in [training-ja-gen-plan.md](../../ja/training/training-ja-gen-plan.md)), totaling `585,181,286` encoded training sequences (`17.30B` tokens at `32K`).

### 4.3 English (`~50B` target, pure LM only)

- **Web LM (`en_web`):** Built from `80` strided shards (`79,040,553` documents) of `HuggingFaceFW/fineweb` `sample/100BT` (general web English, non-Edu). Stage A thresholds: `min_latin = 150`, `min_latin_share = 0.60`, `min_words = 25`, `min_language_score = 0.80`, `max_code_line_share = 0.30`, `max_repeated_lines = 0.30`, keeping `71,738,783` documents (`90.76%`). After isolating `2%` (`1,435,846` documents) strictly into `en-heldout-v1`, filtering exact duplicates (`1,353,761`), spam hosts/farms (`21,292` / `16,953`), and `70,461` documents overlapping the `800`-message / `24`-char `ime-en-v1` benchmark screen produced `en-export-v1`: `68,806,017` train (`159.61B` chars) and `34,453` validation documents (`983,775,073` encoded sequences / `50.87B` tokens at `32K`).
- **Colloquial mining (`en_colloq`):** A hashed logistic classifier trained on `4,000` stratified labeled paragraphs (`zero`/`low`/`mid`/`high` rule bands; 5-fold CV selected the `chat` head with `C = 4.0`, sample AP `0.488`, sample ROC-AUC `0.8566`) mined `en-export-v1` at `chat_min = 0.6, chat_fraction = 1.0` to produce `1,980,237` train / `40,238` validation colloquial paragraphs (`1,966,699` packed train sequences, `99.26M` base tokens at `32K`), capped at `6.0×` repeats (`595.57M` effective tokens).
- **Frozen English benchmark (`ime-en-v1`):** Drawn strictly from `en-heldout-v1` with `430` overlapping items removed (`24`-char anchor screen). Divided into **`development` (`400` items: `200` web + `200` colloq, SHA256 `e2a1eeeb…`)** and **sealed `test` (`400` items: `200` web + `200` colloq, SHA256 `2724091e…`, unopened)**. Evaluates next-word Top-1/3/5, prefix completion (`p1`, `p2`, `p50`), and keystroke savings rate (`KSR`) under beam `16`.

### 4.4 Code-switching design and descriptive `cs-probe-v1`

- **Pure LM mixing:** Trilingual LM windows carry no language prefix tag, learning mixed-script contexts directly from natural web and colloquial co-occurrence.
- **Natural reading anchors (`≤ 16` ASCII chars):** In `<ZH_PY>` and `<JA_KANA>` reading synthesis, short contiguous Latin words or abbreviations naturally present in a segment are preserved in lowercase in the reading sequence while keeping original surface casing in `<OUT>` targets, avoiding synthetic random token splicing.
- **Heldout code-switching probe (`cs-probe-v1`):** `300` Chinese–English (`413` ASCII anchors) and `300` Japanese–English (`423` ASCII anchors) development-only sentences (`sha256` `ca33d4a727851f8cb148ab8b397d5c4d514a1c15d56597c66bd715d27fffbcf9`) used descriptively to monitor mixed-input BPC, teacher-forced accuracy, and ASCII case preservation.

---

## 5. Exact 8-store mixture accounting (`v32768` vs `v49152`)

Both mixtures plan one complete epoch (`seed = 20261128`, `pack_length = 2048`) over the same underlying documents. Originally targeting `2.5%` colloquial token share per language, the global `max_colloq_repeats = 6.0` repeat ceiling capped `zh_colloq` and `en_colloq` at `6.0×` (`~0.54%` and `~0.36%` of mixture tokens) while `ja_colloq` ran at `3.38×–3.39×`, resulting in `1.77%` (`v32768`) and `1.76%` (`v49152`) combined `colloq_lm` share.

| Store | Language / Task | `v32768` Base Seq | `v32768` Eff. Tokens | Repeats (`32K` / `48K`) | `v49152` Base Seq | `v49152` Eff. Tokens |
| --- | --- | ---: | ---: | :---: | ---: | ---: |
| `zh_web` | `zh` / `web_lm` | 789,471,728 | 40,992,820,679 | 1.00 / 1.00 | 780,658,770 | 38,934,313,094 |
| `zh_colloq` | `zh` / `colloq_lm` | 11,030,717 | 911,871,786 | 6.00 / 6.00 | 10,462,932 | 847,367,526 |
| `zh_pinyin` | `zh` / `zh_pinyin` | 534,774,733 | 15,619,279,800 | 1.00 / 1.00 | 534,774,733 | 14,901,104,408 |
| `ja_web` | `ja` / `web_lm` | 1,356,501,788 | 39,998,099,446 | 1.00 / 1.00 | 1,328,928,180 | 37,260,826,901 |
| `ja_colloq` | `ja` / `colloq_lm` | 22,689,776 | 1,469,100,083 | 3.38 / 3.39 | 22,085,826 | 1,370,648,115 |
| `ja_kana` | `ja` / `ja_kana` | 585,181,286 | 17,296,803,789 | 1.00 / 1.00 | 585,181,286 | 16,194,449,578 |
| `en_web` | `en` / `web_lm` | 983,775,073 | 50,872,003,082 | 1.00 / 1.00 | 971,481,879 | 48,519,362,839 |
| `en_colloq` | `en` / `colloq_lm` | 1,966,699 | 595,568,562 | 6.00 / 6.00 | 1,965,193 | 580,385,268 |
| **Total** | — | **4,285,391,600** | **167,755,547,227** | — | **4,235,538,799** | **158,608,457,729** |

*(Note: After `pack_length = 2048` materialization and next-token shifting, planned real input tokens are `163,351,100,297` across `81,505,782` packs [`97.86%` utilization] for `v32768`, and `154,257,919,895` across `76,899,068` packs [`97.95%` utilization] for `v49152`. Language token shares [supervised shares]: `v32768` `zh 34.29%` [`31.81%`], `ja 35.03%` [`32.27%`], `en 30.68%` [`35.92%`]; `v49152` `zh 34.48%` [`31.95%`], `ja 34.57%` [`31.80%`], `en 30.96%` [`36.25%`]. Task token shares in `v32768`: `web_lm 78.60%`, `colloq_lm 1.77%`, `zh_pinyin 9.31%`, `ja_kana 10.31%`.)*

---

## 6. Training and distillation hyperparameters

All four runs use `BF16` mixed precision, `max_pass_tokens = 65,536` (`512` packed sequences per global optimizer update), `bucket_step = 2048`, `chunked_weighted_ce` (`chunk_size = 4096`, `sac_layers = 0`), `weight_decay = 0.1`, `beta1 = 0.9`, `beta2 = 0.95`, `grad_clip = 1.0`, `warmup_steps = 1000`, cosine LR decay to `0.1 × peak_lr`, and uniform `(lang, task)` loss weights (`1.0`). Validation runs in `FP32` on `2,000` seeded examples per store.

| Run | Vocab | Init | Objective | Peak → Min LR | Updates | Planned Input Tokens |
| --- | ---: | --- | --- | --- | ---: | ---: |
| `multi-1b-32k` | 32,768 | Random (`seed=20261130`) | Cross-entropy | `3.0e-4 → 3.0e-5` | 318,382 | 163,351,100,297 |
| `multi-200m-32k` | 32,768 | Random (`seed=20261202`) | Cross-entropy | `6.0e-4 → 6.0e-5` | 318,382 | 163,351,100,297 |
| `multi-200m-32k-kd` | 32,768 | `multi-200m-32k/final.pt` | `0.5·CE + 0.5·KL` (`T=1.0`, `1b-32k` teacher) | `1.5e-4 → 1.5e-5` | 40,000 | 20,522,884,314 |
| `multi-1b-48k` | 49,152 | Random (`seed=20261130`) | Cross-entropy | `3.0e-4 → 3.0e-5` | 300,387 | 154,257,919,895 |
