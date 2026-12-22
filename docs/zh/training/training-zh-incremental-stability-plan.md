# vimeml-zh-v2-20m incremental stability and consensus sliding window plan

Drafted 2026-12-21, development results archived 2026-12-22. The Chinese version, [docs/zh-CN/zh/training/training-zh-incremental-stability-plan.md](../../zh-CN/zh/training/training-zh-incremental-stability-plan.md), is the reference text.

## 1. Context and goal

After removing the 80 ms pause delay in the client, `rs-p05` (`vimeml-zh-v2-20m`) reduced initials items whose displayed candidate changed more than 150 ms after the list appeared on iPhone 13 Pro (240 paired items) from 76% to 30%. The remaining 30% comes from whole-sentence generation latency (`p50 = 127 ms` / `p95 = 237 ms`); hard-freezing at 150 ms drops initials Top-1 from `20.0%` to `16.2%`. Two causes drive this behavior:

1. Full recomputation cost grows linearly with syllable count.
2. Keystroke-by-keystroke generation lacks prefix consistency constraints, causing earlier characters to flip between key n and key n+1.

This plan keeps the 12K vocabulary and `tiny_gpt_zh13` architecture unchanged, combining **single-branch syllable-consensus sliding `[CTX]` decoding** with **cross-keystroke prefix consistency post-training**.

## 2. Single-branch syllable-consensus sliding decoder contract

Implemented in `src/vimeml/deployment/zh_inc_search.py`, reusing the `prefix` KV slots of `kvbatch-v4`:

- **Zero-oracle syllable segmentation (`min_syllable_cuts`)**: dynamic programming over raw keys only; full syllable cost `1.0 - 1e-4 * len`, valid initial (single letter or `zh/ch/sh`) cost `1.35`, apostrophe `'` cost `0.0`, unknown single-character fallback `3.0`.
- **Warm-beam pruning (`warm_beam = true`)**: caches the tail token prefixes of the top 6 reranked candidates from the previous keystroke; the trailing `warm_tail_syls = 3` syllables keep full `beam = 16` search, while earlier positions keep `warm_keep = 5` cached hypotheses plus `free_keep = 2` free competitors. Cache clears whenever the window slides.
- **Unfinished end scoring**: uses the single-byte piece `CONT_CHAR = "\x1d"` (`<0x1D>`, distinct from `\x1e`/`\x1f` used by lexicon prompts), token ID **`37`** in the 12K vocabulary. `rs-p05` scores `log P(EOS=3)`; `inc-kl-r2` scores `logaddexp(log P(3), log P(37) + cont_bias)` (`cont_bias = -0.6`).
- **Self-rescoring and hysteresis**: top 10 candidates are rescored with the model's own LM score (`λ = 1.6`). When `len(prev_top1) >= 2`, candidates preserving prefix `prev_top1[:-1]` receive hysteresis bias `η = 0.6`.
- **Consensus sliding commit**: `allow_forced_commit = false`. Only when active syllables exceed `max_active_syls` (6 or 7), take the longest common character prefix of contenders within `commit_margin = 0.8` nats of the top raw score, align to key boundaries keeping at least `min_lookahead_syls = 3` active syllables, and append committed characters into `[CTX]` / `prefix` KV.
- **Backspace rollback (`SnapshotStackDecoder`)**: pushes `(committed_text, committed_key_pos, ctx_kv_ready, prev_top1, prev_tail_paths)` before advancing; backspacing across a commit boundary restores in O(1).

## 3. Post-training recipe and development selection

All runs continue from `rs-p05` (SHA256 `31f52f2b…8cbc`) and read `development` splits only.

### 3.1 Phase 1 (P1, 8-arm sweep) and zero-training baseline (P0)

P1 tests `<CONT>` slicing, `[CTX]` sliding slicing, cross-keystroke prefix self-distillation KL (`t2 -> t1`), homophone prefix margin loss, and Wait-k interleaved streaming (`inc-wait4` / `inc-wait2`) with 0.5× replay mix. Results on 450 stratified trajectories (`traj_dev_450`) and full guardrails:

| Arm | Colloq dev T1 (diff, p) | Public dev T1 (diff, p) | Newword B (diff) | Newword o (diff) | Std full (vs v1) | `traj_dev_450` T1 / Freeze150 / Flip≥1c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs-p05` (`p0_full_base`) | 42.49 | 56.36 | 30.69 | 29.30 | — | 44.22 / 34.89 / 27.15% |
| `rs-p05` (`p0_slide_s6_eos`) | — | — | — | — | — | 39.11 / 37.56 / 24.02% |
| `inc-ctrl` | 41.98 (−0.51, 0.052) | 56.79 (+0.44, 0.32) | 31.15 (+0.46) | 29.88 (+0.58) | 93.54 (−1) | 38.67 / 37.11 / 23.71% |
| `inc-cont` | 42.13 (−0.35, 0.32) | 55.98 (−0.38, 0.46) | 31.26 (+0.57) | 28.84 (−0.47) | 93.75 (+2) | 39.33 / 37.78 / 21.64% |
| `inc-ctxslide` | 42.27 (−0.22, 0.50) | 55.87 (−0.49, 0.33) | 30.69 (+0.00) | 29.07 (−0.23) | 93.75 (+2) | 40.22 / 38.44 / 20.66% |
| `inc-kl` | 41.52 (−0.97, 0.0084) | 54.94 (−1.42, 0.0020) | 30.11 (−0.57) | 28.14 (−1.16) | 93.54 (−1) | 40.89 / 39.11 / 20.68% |
| `inc-full-w25` | 42.16 (−0.33, 0.40) | 54.70 (−1.66, 0.0015) | 30.57 (−0.12) | 27.56 (−1.74) | 93.47 (−2) | 40.44 / 38.67 / 20.57% |
| `inc-full-lr15` | 42.20 (−0.29, 0.44) | 55.52 (−0.84, 0.069) | 31.38 (+0.69) | 27.91 (−1.40) | 93.61 (0) | 40.67 / 39.11 / 20.61% |
| `inc-wait4` (`waitk_kv100`) | 41.72 (−0.77, 0.045) | 54.09 (−2.27, 0.0001) | 30.11 (−0.57) | 28.84 (−0.47) | 93.96 (+5) | 14.00 / 14.00 / 41.69% |
| `inc-wait2` (`waitk_kv100`) | 42.49 (+0.00, 1.0) | 53.98 (−2.38, 5e-05) | 30.57 (−0.12) | 28.37 (−0.93) | 93.96 (+5) | 5.78 / 5.78 / 49.93% |

Wait-k interleaved streaming dropped accuracy severely (14.0% / 5.8%) and hurt public full decode, so it was discarded. `inc-kl` and `inc-ctxslide` lowered `Flip ≥1c` from 24.02% to 20.66%–20.68% under sliding decoding, motivating Round 2 with full replay.

### 3.2 Round 2 (R2, full 512-slot replay, 4,000 steps)

Full 512-slot replay across `zh-pinyin-v2-12k`, `zh-colloq-{r1,r2,chat2}-12k`, and all four `zh-reuse-*-12k` stores, paired with 200M teacher distillation, `ctxslide`/`kl` objectives, and lower LR (`1.2e-5` / `1.5e-5`) for 4,000 steps. All standard guardrails vs `rs-p05` showed no significant drop:

| Arm | Mode / LR | Colloq dev T1 (diff, p) | Public dev T1 (diff, p) | Newword B (diff) | Newword o (diff) | Std full (vs v1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `r2-ctxslide-w15-lr15` | `ctxslide` / `1.5e-5` | 42.47 (−0.02, 1.0) | 56.50 (+0.14, 0.77) | 31.61 (+0.92) | 28.84 (−0.47) | 93.54 (−1) |
| **`r2-kl-w15-lr12` (`inc-kl-r2`)** | `kl` / `1.2e-5` | **42.53 (+0.04, 0.94)** | **56.50 (+0.14, 0.76)** | **31.38 (+0.69)** | **28.72 (−0.58)** | **93.68 (+1)** |
| `r2-kl-w15-lr12-s2` | `kl` / `1.2e-5` | 42.44 (−0.04, 0.94) | 56.36 (+0.00, 1.0) | 31.03 (+0.34) | 29.42 (+0.12) | 93.41 (−3) |
| `r2-kl-w20-lr12` | `kl` / `1.2e-5` | 42.49 (+0.00, 1.0) | 56.33 (−0.03, 1.0) | 31.26 (+0.57) | 28.61 (−0.70) | 93.75 (+2) |

Same-decoder paired results on full `ime-pinyin-zh-colloq-v1` development (4,552 inputs):

| Pair (candidate vs baseline) | All T1 diff (p) | Initials T1 diff (p) | ΔFlip ≥1c | ΔFlip ≥2c | ΔABA% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `r2_kl_s1_cons_s6` vs `rsp05_cons_s6` | +0.78 (0.021) | +0.78 (0.29) | −1.82% | −0.62% | −0.33% |
| `r2_kl_s1_cons_s7` vs `rsp05_cons_s7` | +0.55 (0.13) | +0.91 (0.14) | −1.68% | −0.42% | +0.06% |
| `r2_kl_s2_cons_s7` vs `rsp05_cons_s7` | +0.58 (0.12) | +0.78 (0.21) | −1.68% | −0.47% | −0.38% |

`r2-kl-w15-lr12` (`inc-kl-r2`, checkpoint SHA256 `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54`; seed-2 replica `r2-kl-w15-lr12-s2`, SHA256 `a65b643f66b30b94fa8817509f62dd2b661b5d28ef8083887eb4ec7963786f80`) advances to Mac / iPhone 13 Pro evaluation ([report](../mac/mac-zh-v2-20m-inc-kl-r2.md)) and preregistered test confirmation ([plan](../benchmarks/confirmation-zh-inc-kl-r2-plan.md)).
