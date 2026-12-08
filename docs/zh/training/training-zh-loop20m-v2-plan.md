# Next-generation `Loop-20M` (`Loop20M-v2`) architecture design and research plan

Drafted 2026-12-04 and committed before training; revised 2026-12-06 (see section 0). The Chinese version, [docs/zh-CN/zh/training/training-zh-loop20m-v2-plan.md](../../zh-CN/zh/training/training-zh-loop20m-v2-plan.md), is the reference text.

> [!IMPORTANT]
> **R&D and evaluation discipline:** Keep `development` validation splits strictly separated from held-out blind confirmation splits throughout the workflow; model selection, hyperparameter sweeps, and hard-negative mining must never read any held-out blind split. On-device promotion requires simultaneously passing numerical alignment gates, end-to-end colloquial merged-pool accuracy gates, and legacy-device (`iPhone 13 Pro`) memory/latency ceilings.

---

## 0. Revision summary (2026-12-06)

After rechecking the plan against the [eight-arm ablation record](../reports/loop20m-ablation-20261130/record.md) and the [dual-iPhone Core ML report](../reports/mac-20261130/zh-loop20m-coreml.md), the plan changes as follows; the sections below are updated to match:

1. **The main line is an unshared narrow-deep model.** The ablation found that the gain at 20M comes from Arch2 and effective depth: every looped arm stayed within `±0.6 pt` of unshared `a1_deep_l18` (`p >= 0.39`). The main candidate is now `b0_arch2_l12`, with `a1_deep_l18` added as a full-budget anchor. Looping keeps one exploratory arm, `b2`; `b1` / `b3` enter training only after passing a random-weight device probe (section 2.3).
2. **Device gates move before training.** Memory, latency and cold load do not depend on weight values, so `kvbatch-v5` packages are exported with random weights and measured on the 13 Pro, together with an investigation of the slow cold loads (section 5, Phase 0b).
3. **New control: the new recipe on the deployed `v2-c40` first.** Stage 3 hard-negative training does not depend on the architecture. Run on `c40` first, it can ship directly and serves as the control for the new architectures (Phase 1).
4. **The Stage 3 reward is the deployed score**: the online `gen + 1.6 × lm`, without length normalization (section 3.3).
5. **A zero-training fix for the fewer-token bias comes first**: a constant $`\beta`$ per token at scoring time, as the baseline for subword regularization (section 3.2, Phase 0c).
6. **Statistics**: every architecture entering confirmation needs at least 2 seeds and a paired test against `c40` (section 4).
7. **New held-out test sets.** The colloquial test has been used once and the public pinyin test twice. Test splits of `ime-pinyin-zh-colloq-v1-r2` and `ime-pinyin-zh-v1-r2` are built and frozen before training starts (section 4.1, Phase 0d).
8. **Japanese line**: `ja-v6` does not move to Arch2 for now. Only porting the Stage 3 recipe to `ja-v6-20m` is considered, under the conditions in section 6.

---

## 1. Background and first-generation diagnostics (Why `Loop20M-v2`)

Combining dual-iPhone Core ML measurements of the five representative first-generation `loop20m` arms (`a0`–`a7`, [ablation record](../reports/loop20m-ablation-20261130/record.md) and [Core ML report](../reports/mac-20261130/zh-loop20m-coreml.md)) with offline error decomposition across 1,548 colloquial development items establishes both the verified technical foundations and the remaining bottlenecks:

### 1.1 Verified technical anchors
1. **Complete Core ML weight deduplication for tied loop layers:** Compiled `.mlmodelc` weight files for `a2`, `a4`, and `a7` stay at `21.66–21.89 MiB` (`24.3–24.9 MiB` total package), confirming that shared looped blocks do not unroll duplicate weights under Apple `mlprogram` INT8 symmetric block quantization (`block_size=32`).
2. **Step-wise LoRA outperforms strict tying and quantizes cleanly:** `a4_adj_lora` (rank-16 LoRA) outperforms un-adapted `a2_cycle_strict` across accuracy metrics while keeping INT8 KV alignment error (`max_abs = 1.81e-5`) tighter than unshared controls.
3. **Linear blending with deployed `v2-20m-c40` helps:** Linear score blending between first-generation base checkpoints (prior to colloquial post-training) and `v2-c40` lifts colloquial development full-pinyin Top-3 to `88.24%` (`+1.55%`) and abbreviated pinyin to `28.42% / 40.96%`. This is an ensemble effect of two different models, which any model that differs from `c40` can give; it is not evidence for looping.
4. **Effective depth is the main source of gain at 20M:** `a1_deep_l18` (18 layers, `d=320`, unshared) leads `a0` by `+2.2 pt` already at 50% of the Stage-1 budget (`p = 0.023`) and reaches `53.8%` self-rescored Top-1 after 45K KD updates, equal to full-budget `ref-kd-base`; no looped arm separates from `a1`.

### 1.2 Three primary bottlenecks in generation 1
1. **On-device physical bottleneck (full-stack looping exceeds legacy memory ceilings and slows rescoring):**
   - `a4_adj_lora` and `a7_cycle_kvshare` run `1 + 8×2 + 1 = 18` effective layers (`d=384, KV=2`), raising post-load resident / peak `phys_footprint` on `iPhone 13 Pro` after loading all three functions to **`91.1–107.3 MiB`** (`+22 MiB` above `v2_c40`, `a0`, and `a1` at `82–85 MiB`, approaching the iOS keyboard extension limit), with `1.6–2.0 s` cold loads and `34.6–36.5 ms` `score_b16` (~`58%` slower).
   - Cross-loop KV reuse (`a7`, `share_loop_kv`) did not reduce peak memory on the Core ML CPU backend and increased latency via graph scheduling overhead. With only 10 search KV layers, `a7` still peaks at `107.3 MiB` like `a4`, so the extra memory does not come from the KV cache; its source is not yet known.
   - By contrast, narrow-deep single-KV-head `a1_deep_l18` (`d=320, KV=1`) held `13 Pro` peak memory to `85.0 MiB` and `score_b16` to `25.5 ms`.
   - Cold load: on the 13 Pro the `score` function loads cold in `1635 ms` for `a1`, `919 ms` for `a0` and `467 ms` for `v2_c40`. Arch2 models are 2–3.5 times slower than `c40`; the cause is not yet known (candidates: graph initialization of the RoPE tables and the GQA expansion).
2. **Objective bottleneck (`82%` of errors are in-pool ranking errors, `RankErr`):**
   - Full-pinyin Top-16 candidate recall in `Rime ∪ Gen` already reaches **`95.35%`**, with search pruning failures accounting for only **`1.0%`**. However, medium-length homophone phrases (synthetic example: `jishishifenzhong`, “计时十分钟” vs “即使十分钟”) lack sequence-level discriminative margin training and lose to high-prior distractors.
3. **Tokenizer and domain distribution bottleneck:**
   - A measurable **SentencePiece fewer-token bias** persists (incorrect predictions use fewer tokens than the reference at nearly a `2:1` ratio, where homophone segmentations merging across word boundaries into fewer subwords outscore multi-subword collocations).
   - First-generation `loop20m` arms lacked multi-turn colloquial post-training ([colloq-c40](training-zh-colloq-plan.md)) and all-initials emphasis, leaving single-model colloquial accuracy (`73.77%`) behind post-trained `v2-c40` (`75.45%`).

---

## 2. `Loop20M-v2` core architecture design

Guiding principle: **the main line takes effective depth from an unshared narrow-deep model and bounds memory with a single KV head; looping and the dual-exit graph are exploratory arms that enter training only after passing the device gates.**

### 2.1 Middle-only selective looping + adjacent one-way LoRA (exploratory arms)

Instead of looping all eight middle layers twice, split the backbone into three functional stages:
- **Encoder Stem (lexical / syllable alignment):** $`L_{\mathrm{pre}}`$ unshared layers; maps Chinese context and `[READ] keys [OUT]` pinyin tokens into aligned syllable-morpheme states.
- **Latent Refinement Core (semantic disambiguation core):** $`L_{\mathrm{loop}}`$ layers `× 2` passes (Adjacent + step-specific rank-16 LoRA + per-step RMSNorm), using **Adjacent** unrolling (best locality in generation-1 profiling).
- **Decoder Head (subword projection):** $`L_{\mathrm{post}} = 2`$ unshared layers + Tied Embedding LM Head; projects refined hidden states back to the `12,288` subword vocabulary.

### 2.2 Shared-weight Dual-Exit graph (1-pass search, 2-pass pool reranking)

Within a single pause-triggered decoding event on device, `scored` (constrained beam-search step) executes **15–28 consecutive times** (>80% of runtime) where `beam=16` already achieves `93%+` pool recall, whereas `score_b16` (batched candidate-pool rescoring) executes **only once**.

```mermaid
flowchart LR
    In["Input IDs"] --> Stem["Stem Layers"]
    Stem --> Loop1["Middle Core: Pass 1 (LoRA-0)"]
    Loop1 --> ExitGate{"Inference Mode"}
    ExitGate -->|"Fast Path: prefix / scored (Beam Search)"| PostFast["Post Layers (2L) + Tied Head"]
    ExitGate -->|"Deep Path: score_b16 (Pool Reranking)"| Loop2["Middle Core: Pass 2 (LoRA-1)"]
    Loop2 --> PostDeep["Post Layers (2L, Shared) + Tied Head"]
```

- **Training:** One forward pass evaluates both the Pass-1 and Pass-2 exits jointly with zero extra parameters (`Post Layers` and `LM Head` weights are shared).
- **Core ML export (`kvbatch-v5`):** `prefix` and `scored` bind to the Fast Path, `score` to the Deep Path. Deep Path latency is extrapolated from generation-1 measurements (see the note in section 2.3) and must be measured in Phase 0b.

### 2.3 Candidate arm matrix (~20.0M parameters, `vocab=12288`)

| Arm | Topology `(Pre + Loop×2 + Post)` | Effective depth (Fast / Deep) | Shape `(d, FFN, H / KV_H, D_h)` | Search KV layers | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`a1_deep_l18`** | `18` unshared layers (measured in generation 1) | `18 / 18` | `(320, 672, 5/1, 64)` + SwiGLU | `18 × 1` | **Anchor**: best generation-1 arm, retrained at full budget as a known reference |
| **`b0_arch2_l12`** | `12` unshared layers | `12 / 12` | `(320, 1152, 5/1, 64)` + SwiGLU | `12 × 1` | **Main candidate**: `a1` with fewer layers and a wider FFN; tests whether fewer layer dispatches keep quality while loading and searching faster |
| **`b2_midloop_d320_kv1`** | `2 + 6×2 + 2` (Adjacent + LoRA-16) | `10 / 16` | `(320, 1088, 5/1, 64)` + SwiGLU | `10 × 1` | **Only looped exploratory arm**: single KV head, 16-layer Deep Path; `score16` extrapolated from `a1` at about `22.6 ms` plus LoRA overhead |
| `b1_midloop_d384` | `3 + 4×2 + 2` (Adjacent + LoRA-16) | `9 / 13` | `(384, 1024, 6/2, 64)` + SwiGLU | `9 × 2` | Conditional: trained only if Phase 0b measurements pass the gates |
| `b3_midloop_gated` | Same as `b1` + step gate $`g_t = \sigma(W_g h)`$ | `9 / 13` | `(384, 1024, 6/2, 64)` + Residual Gate | `9 × 2` | Conditional: as `b1` |

**Why `b1` / `b3` are conditional**: on the 13 Pro, `score16` (p48) is `21.70 ms` for 9-layer `d=384` `v2_c40` and `34.58 ms` for 18-layer `d=384` `a4`. Interpolating linearly by layer gives about `27.4 ms` for 13 layers, above the `26.5 ms` gate before LoRA. They are also `d=384` looped models and may hit the same unexplained `107 MiB` peak as `a4` / `a7`.

---

## 3. Three-stage training and alignment recipe

### 3.1 Stage 1: Knowledge distillation (dual-exit progressive KD for looped arms)
- **Teacher signal:** `Top-K` sparse log-probabilities (`Sparse Logits KD`) plus ground-truth cross-entropy from a same-vocabulary 200M / 800M teacher.
- **Unshared arms** (`a1`, `b0`): single-exit KD, as for `ref-kd-base`.
- **Joint dual-exit objective for looped arms:**

```math
\mathcal{L}_{\mathrm{S1}} = (1 - \alpha) \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{fast}}, z^{\mathrm{teacher}}\big) + \alpha \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{deep}}, z^{\mathrm{teacher}}\big), \quad \alpha = 0.75
```

> [!TIP]
> Retaining a `0.25` KD weight on `z_fast` serves two purposes: (1) forcing Stem + Pass-1 Loop to learn a complete standalone generation distribution for high Fast Path recall, and (2) preventing Pass 1 from collapsing into an identity map so Pass 2 (`LoRA-1`) specializes in resolving remaining homophone ambiguity.

### 3.2 Stage 2: Colloquial multi-task alignment + subword regularization
1. **Expanded mixture (extending `colloq-c40`):**
   - **55% Task mode `[BOS, CTX] c [READ] k [OUT] y [EOS]`:** Full pinyin (`65%`), all-initials (`20%`), mixed (`15%`), emphasizing **4–10 character colloquial verb-object / classifier / command phrases** and **cross-message newline context (`single_bos_nl`)** to match multi-turn input without `EOS -> BOS` regression.
   - **45% Plain LM mode `[BOS] c y`:** Preserves standalone LM calibration for rescoring and next-phrase prediction, preventing divergence between Task and LM behavior.
2. **Zero-training baseline: a constant $`\beta`$ per token:**
   - Score candidates as $`s(y) + \beta \cdot n_{\mathrm{tok}}(y)`$, with $`\beta`$ calibrated on the colloquial development set; no training cost.
   - Subword regularization is kept only if it beats this baseline on development.
3. **Target-side subword regularization (addressing fewer-token bias):**
   - Apply SentencePiece sampling `sp.encode(y, enable_sampling=True, alpha=0.15, nbest_size=4)` to Chinese target text $`y`$ only (leaving `keys` deterministic).
   - Side effect: training spreads probability over several segmentations while inference scores only the deterministic one, so its $`\log P`$ drops overall, by an amount that varies with the number of segmentations. It is ablated separately, together with item 2.

### 3.3 Stage 3: Automated phonetic hard-negative mining & dual-head SimPO

Add a short sequence-level contrastive phase (~`5%–10%` of Stage 2 updates, `LR = 1e-5`) targeting the `82%` in-pool `RankErr` failure mode. It does not depend on the architecture and is run first on the deployed `v2-c40` (Phase 1).

**1. Automated hard-negative construction (train split only, never touching eval splits)**

- Decode Rime dictionary + current-model generation candidates $`\mathcal{C}(c, k)`$ over the large colloquial training pool;
- Keep `50K–150K` quadruples $`(c, k, y^+, y^-)`$ where the current model ranks $`y^-`$ first under the deployed score and the teacher confirms (filtering genuine ambiguities). Chinese positives and negatives with the same pinyin have the same number of characters, so the margin is not length-normalized:

```math
\log P_T(y^+ \mid c) - \log P_T(y^- \mid c) > \delta
```

**2. Reward equal to the deployed score (`SimPO + SFT` anchor)**

- The online ranking score is unnormalized `gen + 1.6 × lm`, and the reward matches it:

```math
r(y) = \log P_{\theta}(y \mid c, k) + \lambda \log P_{\theta}(y \mid c), \quad \lambda = 1.6
```

```math
\mathcal{L}_{\mathrm{S3}} = -\log \sigma\Big(\beta_{\mathrm{S3}} \big(r(y^+) - r(y^-) - \gamma\big)\Big) + \mu \cdot \mathcal{L}_{\mathrm{SFT}}(y^+)
```

- No $`1/\lvert y \rvert^{\eta}`$ normalization: Chinese homophone candidates have equal character counts, so dividing by characters does not change the ranking, and dividing by tokens would reintroduce the token-count bias of section 1.2. If the inference score formula changes, the training reward changes with it.
- The positive SFT anchor ($`\mu = 0.5`$) preserves absolute log-probability calibration and prevents entropy collapse or long-sentence degradation.
- For dual-exit arms, $`r`$ is computed on the Deep Path.

---

## 4. On-device Core ML acceptance gates & selection criteria

Promotion into client integration requires clearing all hard gates across development sets and both reference iPhones:

| Axis | Metric | Hard gate | Reference (`v2_c40` / `a1_deep_l18`) |
| :--- | :--- | :--- | :--- |
| **Size & quantization** | `.mlmodelc` size / INT8 `max_abs` | `≤ 25.0 MiB` / `kv-int8 ≤ 3e-4` | `23.2–24.3 MiB` / `4.0e-5` |
| **Legacy memory ceiling** | `iPhone 13 Pro` 3-function resident / peak `phys_footprint` | **Resident `≤ 66 MiB`, Peak `≤ 88 MiB`** | `v2_c40`: `61.6 / 82.4 MiB`, `a1`: `62.4 / 85.0 MiB` |
| **Cold load latency** | `iPhone 13 Pro` single-function cold load | **`≤ 1100 ms`** | `v2_c40`: `467 ms`, `a0`: `919 ms`, `a1`: `1635 ms` (fails; investigated in Phase 0b) |
| **Runtime latency** | `13 Pro` `p80 step16` (Fast) / `p80 score16` (Deep) | **`step16 ≤ 5.5 ms`, `score16 ≤ 26.5 ms`** | `v2_c40`: `5.18 / 22.7 ms`, `a1`: `6.14 / 26.4 ms` |
| **Development quality** | Colloquial dev merged-pool Top-1 (full / initials) | Over `v2_c40` in same pipeline: **full `≥ +1.5%`, initials `≥ +2.0%`**, non-negative typo net delta | `v2_c40` merged baseline: `74.7%` (full) / `27.1%` (initials) |
| **Statistics** | Seeds and test | **≥ 2 seeds** per architecture entering confirmation, both passing the development gates; sentence-clustered paired sign-flip test against `c40` | Generation-1 ablation was single-seed, with most gaps within `±1 pt` |

`a1` is also slightly over the `step16` gate (`6.14 ms` vs `5.5 ms`). `b0` has fewer layers and should do better; Phase 0b measurements decide.

### 4.1 Held-out test sets

| Test set | Status | Use in this plan |
| :--- | :--- | :--- |
| `ime-pinyin-zh-colloq-v1-r1` test (775 sentences) | Used once (`colloq-c40` confirmation, 2026-11-23) | No further confirmation use |
| `ime-pinyin-zh-v1-r1` test (576 sentences) | Used twice (v2-20m and `colloq-c40` confirmations) | No further confirmation use |
| `ime-standard-zh-v1-r1` blind full-pinyin rerank | Used several times | Descriptive guard only |
| **`ime-pinyin-zh-colloq-v1-r2` test** (new) | Built and frozen in Phase 0d | Primary hypothesis |
| **`ime-pinyin-zh-v1-r2` test** (new) | Built and frozen in Phase 0d | Public pinyin guard |

Rules for the new sets:
- Same pipeline as r1 ([prepare_pinyin_colloq_zh.py](../../../scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py), [prepare_pinyin_ime_zh.py](../../../scripts/zh/benchmarks/prepare_pinyin_ime_zh.py)) with new seeds, excluding every dialogue and document used in either r1 split.
- The Tieba heldout split has only 45 posts, nearly all used by r1; colloquial r2 takes no Tieba items, and its 200-item quota goes to Douban and MMChat (100 each).
- Overlap-screened against all training corpora and then frozen, half development and half test. The r2 development split is descriptive only; selection still uses r1 development.
- Any training source added after the freeze (Stage 3 hard-negative pools included) is overlap-screened against the r2 test first; flagged training documents are removed and the test is left unchanged.

**Phase 0d freeze record (2026-12-08):**

| Test set | Draft items | Dropped by full training-corpus overlap screen | Frozen `development` (sent / inputs) | Frozen `test` (sent / inputs) | manifest SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `ime-pinyin-zh-colloq-v1-r2` ([manifest](../../../outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json)) | 2,000 (`lccc` 600, `r1` 600, `douban` 400, `mmchat` 400) | 415 (`r1` 221, `lccc` 104, `mmchat` 82, `douban` 8) | 788 / 4,638 | 797 / 4,710 | `6018542b…` |
| `ime-pinyin-zh-v1-r2` ([manifest](../../../outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2/manifest.json)) | 1,200 (300 per source, no shortfall) | 77 (`kdconv` 28, `cped` 17, `risawoz` 17, `crosswoz` 15) | 559 / 3,346 | 564 / 3,372 | `1561cfbc…` |
| `ime-pinyin-zh-newword-v1` test version ([manifest](../../../outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2/manifest.json)) | `a` 157 / `b` 156 / `o` 157 (1 `ORG` had no partner; from the two r2 `test` splits) | 0 clusters | — | `a` 157 / 940, `b` 156 / 934, `o` 157 / 934 | `6084a42f…` |

- Deviations: all four dialogue sources in `ime-pinyin-zh-v1-r2` met the full 300-dialogue quota (zero shortfall); when both heldout and train screen files share the screen directory, [prepare_pinyin_colloq_zh.py](../../../scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py) prefers `*-heldout-screen-*.jsonl` before falling back to `*-screen-*.jsonl` so short-utterance `sha1[:16]` collisions from later train screens cannot admit unscreened heldout turns and r1 remains byte-for-byte reproducible; full overlap screening covered 176 training corpus files (161,684,216 documents).

---

## 5. Phased roadmap

1. **Phase 0: Preparation without training**
   - **0a Evaluation loop** (0.5 day): wire `Rime ∪ Gen` unified candidate-pool Top-1 and mean homophone positive-vs-negative margin scripts into development callbacks, replacing static PPL-only checkpoint selection.
   - **0b Random-weight device probe** (about 1 day, Mac and devices): export `a1`, `b0`, `b1`, `b2`, `b3` as `kvbatch-v5` hybrid-INT8 packages with random weights and measure resident/peak memory, cold load, `step16` and `score16` on the 13 Pro. Investigate cold load at the same time: for `a1` / `b0`, try precomputing the RoPE tables as constants and an alternative GQA expansion, and compare cold loads. Architectures that fail the gates do not enter training.
   - **0c Zero-training token correction**: calibrate $`\beta`$ on `c40`'s colloquial development scores and report the Top-1 change.
   - **0d New held-out test sets** (about 1 day): build and freeze both r2 sets per section 4.1, committing their manifests before any new training starts.
2. **Phase 1: Stage 3 on `v2-c40`**
   - Mine hard negatives and run SimPO on `c40` per section 3.3; report development Top-1, margin and Standard rerank.
   - If development passes, it can go through its own preregistered r2 confirmation and, if confirmed, replace the deployed `v2-20m` with no Core ML or client changes.
   - The result is the recipe control for Phase 2.
3. **Phase 2: Full-budget training**
   - Architectures passing Phase 0b are trained with full-budget Stage 1 KD + Stage 2 + the Phase 1 recipe, 2 seeds each.
   - Ablate the $`\beta`$ correction, subword regularization and Stage 3 separately on development.
4. **Phase 3: Preregistered confirmation and keyboard integration**
   - Commit the confirmation plan and code first, then confirm once on the r2 test (primary hypothesis: colloquial r2 test Top-1 above `c40`; guard: no significant drop on the public pinyin r2 test).
   - Export final hybrid-INT8 packages, recheck the gates on both iPhones, and integrate into the client.

---

## 6. Japanese line

`vimeml-ja-v6` performs well, and Japanese does not move to Arch2 for now (that needs new pretraining; v6 pretraining was about 1.08M updates). Porting the Stage 3 recipe to `ja-v6-20m` first requires:

1. **Error decomposition**: `AzooKey ∪ Gen` pool recall on Japanese development, and the shares of ranking errors and recall failures; hard negatives only if ranking errors dominate.
2. **Notation variants are never negatives**: one Japanese reading has several correct notations (kanji, kana and others), all counted correct by lenient Top-1; hard-negative mining must exclude them from negatives.
3. **No length normalization in the reward**: Japanese candidates for one reading can differ in length; as in section 3.3, the reward is the deployed `gen + 1.6 × lm`.
4. **New held-out test sets**: the test splits of `ime-kana-ja-v1` and `ime-kana-ja-colloq-v1` are both used; new Japanese test splits are built and frozen before any confirmation.
