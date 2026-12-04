# Next-generation `Loop-20M` (`Loop20M-v2`) architecture design and research plan

Drafted 2026-12-04 and committed before training. The Chinese version, [docs/zh-CN/zh/training/training-zh-loop20m-v2-plan.md](../../zh-CN/zh/training/training-zh-loop20m-v2-plan.md), is the reference text.

> [!IMPORTANT]
> **R&D and evaluation discipline:** Keep `development` validation splits strictly separated from held-out blind confirmation splits throughout the workflow; model selection, hyperparameter sweeps, and hard-negative mining must never read any held-out blind split. On-device promotion requires simultaneously passing numerical alignment gates, end-to-end colloquial merged-pool accuracy gates, and legacy-device (`iPhone 13 Pro`) memory/latency ceilings.

---

## 1. Background and first-generation diagnostics (Why `Loop20M-v2`)

Combining dual-iPhone Core ML measurements of the five representative first-generation `loop20m` arms (`a0`–`a7`, [ablation record](../reports/loop20m-ablation-20261130/record.md) and [Core ML report](../reports/mac-20261130/zh-loop20m-coreml.md)) with offline error decomposition across 1,548 colloquial development items establishes both the verified technical foundations and the remaining bottlenecks:

### 1.1 Verified technical anchors
1. **Complete Core ML weight deduplication for tied loop layers:** Compiled `.mlmodelc` weight files for `a2`, `a4`, and `a7` stay at `21.66–21.89 MiB` (`24.3–24.9 MiB` total package), confirming that shared looped blocks do not unroll duplicate weights under Apple `mlprogram` INT8 symmetric block quantization (`block_size=32`).
2. **Step-wise LoRA outperforms strict tying and quantizes cleanly:** `a4_adj_lora` (rank-16 LoRA) outperforms un-adapted `a2_cycle_strict` across accuracy metrics while keeping INT8 KV alignment error (`max_abs = 1.81e-5`) tighter than unshared controls.
3. **Clear complementary signal with deployed `v2-20m-c40`:** Linear score blending between first-generation base checkpoints (prior to colloquial post-training) and `v2-c40` lifts colloquial development full-pinyin Top-3 to `88.24%` (`+1.55%`) and abbreviated pinyin to `28.42% / 40.96%`.

### 1.2 Three primary bottlenecks in generation 1
1. **On-device physical bottleneck (full-stack looping exceeds legacy memory ceilings and slows rescoring):**
   - `a4_adj_lora` and `a7_cycle_kvshare` run `1 + 8×2 + 1 = 18` effective layers (`d=384, KV=2`), raising post-load resident / peak `phys_footprint` on `iPhone 13 Pro` after loading all three functions to **`91.1–107.3 MiB`** (`+22 MiB` above `v2_c40`, `a0`, and `a1` at `82–85 MiB`, approaching the iOS keyboard extension limit), with `1.6–2.0 s` cold loads and `34.6–36.5 ms` `score_b16` (~`58%` slower).
   - Cross-loop KV reuse (`a7`, `share_loop_kv`) did not reduce peak memory on the Core ML CPU backend and increased latency via graph scheduling overhead.
   - By contrast, narrow-deep single-KV-head `a1_deep_l18` (`d=320, KV=1`) held `13 Pro` peak memory to `85.0 MiB` and `score_b16` to `25.5 ms`.
2. **Objective bottleneck (`82%` of errors are in-pool ranking errors, `RankErr`):**
   - Full-pinyin Top-16 candidate recall in `Rime ∪ Gen` already reaches **`95.35%`**, with search pruning failures accounting for only **`1.0%`**. However, medium-length homophone phrases (synthetic example: `jishishifenzhong`, “计时十分钟” vs “即使十分钟”) lack sequence-level discriminative margin training and lose to high-prior distractors.
3. **Tokenizer and domain distribution bottleneck:**
   - A measurable **SentencePiece fewer-token bias** persists (incorrect predictions use fewer tokens than the reference at nearly a `2:1` ratio, where homophone segmentations merging across word boundaries into fewer subwords outscore multi-subword collocations).
   - First-generation `loop20m` arms lacked multi-turn colloquial post-training ([colloq-c40](training-zh-colloq-plan.md)) and all-initials emphasis, leaving single-model colloquial accuracy (`73.77%`) behind post-trained `v2-c40` (`75.45%`).

---

## 2. `Loop20M-v2` core architecture design

Guiding principle: **focus looped compute on a mid-stack semantic disambiguation core, bound KV memory with 1–2 KV heads, and decouple search speed from reranking depth via a shared-weight Dual-Exit graph.**

### 2.1 Middle-only selective looping + adjacent one-way LoRA

Instead of looping all eight middle layers twice, split the backbone into three functional stages:
- **Encoder Stem (lexical / syllable alignment):** $`L_{\mathrm{pre}} = 3`$ unshared layers; maps Chinese context and `[READ] keys [OUT]` pinyin tokens into aligned syllable-morpheme states.
- **Latent Refinement Core (semantic disambiguation core):** $`L_{\mathrm{loop}} = 4`$ or $`5`$ layers `× 2` passes (Adjacent + step-specific rank-16 LoRA + per-step RMSNorm); specializes in cross-word collocation inference and homophone disambiguation using **Adjacent** unrolling (best L2 locality in generation-1 Mac profiling).
- **Decoder Head (subword projection):** $`L_{\mathrm{post}} = 2`$ unshared layers + Tied Embedding LM Head; projects refined hidden states back to the `12,288` subword vocabulary.

### 2.2 Shared-weight Dual-Exit graph (1-pass search, 2-pass pool reranking)

Within a single pause-triggered decoding event on device, `scored` (constrained beam-search step) executes **15–28 consecutive times** (>80% of runtime) where `beam=16` already achieves `93%+` pool recall, whereas `score_b16` (batched candidate-pool rescoring) executes **only once**.

```mermaid
flowchart LR
    In["Input IDs"] --> Stem["Stem Layers (3L)"]
    Stem --> Loop1["Middle Core: Pass 1 (4L, LoRA-0)"]
    Loop1 --> ExitGate{"Inference Mode"}
    ExitGate -->|"Fast Path: prefix / scored (Beam Search)"| PostFast["Post Layers (2L) + Tied Head"]
    ExitGate -->|"Deep Path: score_b16 (Pool Reranking)"| Loop2["Middle Core: Pass 2 (4L, LoRA-1)"]
    Loop2 --> PostDeep["Post Layers (2L, Shared) + Tied Head"]
```

- **Training:** One forward pass evaluates both Pass-1 exit (`3 + 4 + 2 = 9` effective layers) and Pass-2 exit (`3 + 4×2 + 2 = 13` effective layers) jointly with zero extra parameters (`Post Layers` and `LM Head` weights are shared).
- **Core ML export (`kvbatch-v5`):**
  - Bind `prefix` and `scored` to **Fast Path (`9L`)**: expected to match or beat deployed 9-layer `v2_c40` in search speed, targeting ~`40%` lower search latency on `iPhone 13 Pro` with only **9 KV cache layers**.
  - Bind `score` to **Deep Path (`13–15L`)**: applies full 2-pass disambiguation during stateless batched candidate scoring without adding persistent KV cache overhead; target `score_b16` latency is ~`17–19 ms` on `iPhone 16 Pro Max` and ~`25–27 ms` on `iPhone 13 Pro` (to be measured on device).

### 2.3 Candidate arm matrix (strictly ~20.0M parameters, `vocab=12288`)

Drop `cycle_strict` (unadapted sharing) and `share_loop_kv` (Core ML CPU memory penalty) and focus on four orthogonal arms:

| Arm | Topology `(Pre + Loop×2 + Post)` | Effective depth (Fast / Deep) | Shape `(d, FFN, H / KV_H, D_h)` | Search KV layers | Hypothesis & role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`b0_arch2_l12`** | `12` unshared layers (control baseline) | `12 / 12` | `(320, 1152, 5/1, 64)` + SwiGLU | `12 × 1` | Deep-thin unshared baseline (evolved from `a1_deep_l18` with fewer layer dispatches and wider FFN) |
| **`b1_midloop_d384`** | `3 + 4×2 + 2` (Adjacent + LoRA-16) | **`9 / 13`** | `(384, 1024, 6/2, 64)` + SwiGLU | **`9 × 2`** | **Balanced primary candidate:** wider 9-param-layer backbone; Fast 9L search + Deep 13L rescoring |
| **`b2_midloop_d320_kv1`** | `2 + 6×2 + 2` (Adjacent + LoRA-16) | **`10 / 16`** | `(320, 1088, 5/1, 64)` + SwiGLU | **`10 × 1`** | **Minimal-memory deep candidate:** pairs single KV head with 16-layer deep rescoring for `13 Pro` |
| **`b3_midloop_gated`** | Same as `b1` + step gate $`g_t = \sigma(W_g h)`$ | **`9 / 13`** | `(384, 1024, 6/2, 64)` + Residual Gate | **`9 × 2`** | Tests whether adaptive residual gating improves multi-pass phrase disambiguation over fixed LoRA |

---

## 3. Three-stage training and alignment recipe

### 3.1 Stage 1: Dual-exit progressive knowledge distillation
- **Teacher signal:** `Top-K` sparse log-probabilities (`Sparse Logits KD`) plus ground-truth cross-entropy from a same-vocabulary 200M / 800M teacher.
- **Joint dual-exit objective:**

```math
\mathcal{L}_{\mathrm{S1}} = (1 - \alpha) \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{fast}}, z^{\mathrm{teacher}}\big) + \alpha \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{deep}}, z^{\mathrm{teacher}}\big), \quad \alpha = 0.75
```

> [!TIP]
> Retaining a `0.25` KD weight on `z_fast` serves two purposes: (1) forcing Stem + Pass-1 Loop to learn a complete standalone generation distribution for high Fast Path recall, and (2) preventing Pass 1 from collapsing into an identity map so Pass 2 (`LoRA-1`) specializes in resolving remaining homophone ambiguity.

### 3.2 Stage 2: Colloquial multi-task alignment + subword regularization
1. **Expanded mixture (extending `colloq-c40`):**
   - **55% Task mode `[BOS, CTX] c [READ] k [OUT] y [EOS]`:** Full pinyin (`65%`), all-initials (`20%`), mixed (`15%`), emphasizing **4–10 character colloquial verb-object / classifier / command phrases** and **cross-message newline context (`single_bos_nl`)** to match multi-turn input without `EOS -> BOS` regression.
   - **45% Plain LM mode `[BOS] c y`:** Preserves standalone LM calibration for rescoring and next-phrase prediction, preventing divergence between Task and LM behavior.
2. **Target-side subword regularization (addressing fewer-token bias):**
   - Apply SentencePiece sampling `sp.encode(y, enable_sampling=True, alpha=0.15, nbest_size=4)` to Chinese target text $`y`$ only (leaving `keys` deterministic), exposing the model to alternative subword segmentations so fewer-token merges no longer gain a systematic 1–2 nat prior bonus.

### 3.3 Stage 3: Automated phonetic hard-negative mining & dual-head SimPO

Add a short sequence-level contrastive phase (~`5%–10%` of Stage 2 updates, `LR = 1e-5`) targeting the `82%` in-pool `RankErr` failure mode:

1. **Automated hard-negative construction (train split only, never touching eval splits):**
   - Decode Rime dictionary + Stage 2 generation candidates $`\mathcal{C}(c, k)`$ over the large colloquial training pool;
   - Keep `50K–150K` quadruples $`(c, k, y^+, y^-)`$ where Stage 2 or Rime ranks $`y^-`$ ahead of $`y^+`$ and the teacher confirms (filtering genuine ambiguities):

     ```math
     \frac{1}{\lvert y^+ \rvert}\log P_T(y^+ \mid c) - \frac{1}{\lvert y^- \rvert}\log P_T(y^- \mid c) > \delta
     ```

2. **Dual-head length-normalized margin objective (`SimPO + SFT` anchor):**
   Jointly separate $`y^+`$ and $`y^-`$ across Deep Path Task and LM heads:

   ```math
   r_{\mathrm{joint}}(y) = \frac{1}{\lvert y \rvert^{\eta}} \Big(\log P_{\theta}^{\mathrm{deep}}(y \mid c, k) + \lambda \log P_{\theta}^{\mathrm{deep}}(y \mid c)\Big), \quad \eta = 0.7,\ \lambda = 1.1
   ```

   ```math
   \mathcal{L}_{\mathrm{S3}} = -\log \sigma\Big(\beta \big(r_{\mathrm{joint}}(y^+) - r_{\mathrm{joint}}(y^-) - \gamma\big)\Big) + \mu \cdot \mathcal{L}_{\mathrm{SFT}}(y^+)
   ```

   - The positive SFT anchor ($`\mu = 0.5`$) preserves absolute log-probability calibration and prevents entropy collapse or long-sentence degradation.

---

## 4. On-device Core ML acceptance gates & selection criteria

Promotion into client integration requires clearing all hard gates across development sets and both reference iPhones:

| Axis | Metric | Hard gate | Reference (`v2_c40` / `a1_deep_l18`) |
| :--- | :--- | :--- | :--- |
| **Size & quantization** | `.mlmodelc` size / INT8 `max_abs` | `≤ 25.0 MiB` / `kv-int8 ≤ 3e-4` | `23.2–24.3 MiB` / `4.0e-5` |
| **Legacy memory ceiling** | `iPhone 13 Pro` 3-function resident / peak `phys_footprint` | **Resident `≤ 66 MiB`, Peak `≤ 88 MiB`** | `v2_c40`: `61.6 / 82.4 MiB` (`a4` eliminated at `107 MiB`) |
| **Cold load latency** | `iPhone 13 Pro` single-function cold load | **`≤ 1100 ms`** | `v2_c40`: `~450 ms`, `a0`: `~900 ms` |
| **Runtime latency** | `13 Pro` `p80 step16` (Fast) / `p80 score16` (Deep) | **`step16 ≤ 5.5 ms`, `score16 ≤ 26.5 ms`** | `v2_c40`: `5.18 / 22.7 ms`, `a1`: `6.14 / 26.4 ms` |
| **Candidate quality gain** | Colloquial dev merged-pool Top-1 (full / initials) | Over `v2_c40` in same pipeline: **full `≥ +1.5%`, initials `≥ +2.0%`**, non-negative typo net delta | `v2_c40` merged baseline: `74.7%` (full) / `27.1%` (initials) |

---

## 5. Phased roadmap

1. **Phase 0: Evaluation loop integration (0.5 day)**
   - Wire `Rime ∪ Gen` unified candidate-pool Top-1 accuracy and mean homophone positive-vs-negative log-prob margin scripts into `VimeML` development callbacks to replace static PPL-only checkpoint selection.
2. **Phase 1: Fast architecture screening + on-device hardware check**
   - Train `b0`–`b3` under a fixed Stage 1 / KD step budget;
   - **Export `kvbatch-v5` dual-exit Core ML packages on Mac and measure `iPhone 13 Pro` memory and latency before full post-training**: immediately prune any topology with `13 Pro` peak `> 88 MiB` or `score16 > 27 ms`, advancing only `1–2` physically compliant candidates.
3. **Phase 2: Stage 2 colloquial + subword regularization & Stage 3 hard-negative SimPO**
   - Run full colloquial multi-task training and hard-negative contrastive fine-tuning on the surviving `1–2` architectures;
   - Measure isolated development ablations for subword regularization and Stage 3 SimPO on Top-1 and calibration stability.
4. **Phase 3: Dual-iPhone blind confirmation & keyboard integration**
   - Export final hybrid-INT8 Core ML packages, wire into the unified candidate arbitration pipeline, and clear held-out blind and typo confirmation gates prior to shipping.
