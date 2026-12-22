# vimeml-zh-v2-20m incremental stabilization (`inc-kl-r2`): Mac Core ML and iPhone 13 Pro report

Recorded 2026-12-22. The Chinese version, [docs/zh-CN/zh/mac/mac-zh-v2-20m-inc-kl-r2.md](../../zh-CN/zh/mac/mac-zh-v2-20m-inc-kl-r2.md), is the reference text.

## 1. Artifacts and setup

- Source checkpoint: `r2-kl-w15-lr12` (`inc-kl-r2`, step 4,000, continued from `rs-p05`), SHA256 `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54`.
- FP32 inference bundle: `artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference/` (`manifest.json` SHA256 `e820574a5a290687d476cb38532aa3bd0b20e957f47772f23e0b205fc19eb287`, `weights.pt` SHA256 `2807f3203dcdbf3866653b0f1df87d8afb8d35bd5d227be15e431c9ff650b1cc`).
- Shape and tokenizer match `rs-p05` and `colloq-c40` (12,288 Unigram, d384, 9 layers, 6 heads, SwiGLU 960, context 128, 20,036,736 parameters).
- Tested in `Vime-Engine-ios` branch `exp/inc20m-eval` (`463ce4d`), where `ChineseConsensusSlidingDecoder` matches `src/vimeml/deployment/zh_inc_search.py`. One Release + `VIME_EVAL` build bundled both `rs-p05` and `inc-kl-r2` Core ML packages, alternating per item with `zh.pauseDelayMs = 0`.

## 2. Mac Core ML `kvbatch-v4` build, alignment, and incremental checks

Environment: `macOS 27.3 (arm64)`, Python `3.11.17`, PyTorch `2.7.1`, NumPy `2.3.5`, SentencePiece `0.2.1`, coremltools `9.0`.

| Check | Result | Gate | Verdict |
| --- | --- | --- | --- |
| Stateless FP32 vs PyTorch (5 checks) | `max_abs = 5.01e-05`, 0 rows outside | `< 3e-4`, 0 rows | Pass |
| `kvbatch-v4` check (eager / traced `fp32kv`) | `4.67e-05` / `4.67e-05` | `< 3e-4` | Pass |
| `kvbatch-v4` 4-function alignment (`logits`/`scored`/`score`/`prefix`) | `max_abs = 5.82e-05`, 0 rows outside | `< 3e-4`, 0 rows | Pass |
| Fixture (step vs stateless / score sums / order) | `1.91e-05` / `1.50e-05` / `8/8` | — | Pass |
| `int8-merged` / iOS `.mlmodelc` size | `23,271,109` B / `22 MB` | matches `rs-p05` | Pass |
| 125-case `search` displayed Top-1 (`vs_fp32_fixture` & `vs_reference`) | `123 / 125` (`exact = 42/125`, `max_common_score_diff = 0.1729`, `p50 = 87.0 ms`) | `>= 123/125` | Pass |

Two near-tie displayed Top-1 swaps occurred:

- `zh-pin-kdconv-fd8dc9c928/mixed`: score diff `0.0101`;
- `zh-pin-risawoz-78d5a24491/initials`: score diff `0.0285`.

Mac same-session latency (`p50`, ms):

| Prompt | Model | `prompt_prefix` | `extend_prefix_1` | `scored_step_b16` | `score_b16` |
| --- | --- | ---: | ---: | ---: | ---: |
| 48 | `rs-p05` | 3.71 | 1.39 | 3.47 | 17.10 |
| 48 | `inc-kl-r2` | 3.40 | 1.25 | 3.36 | 17.10 |
| 80 | `rs-p05` | 4.64 | 1.27 | 3.49 | 17.68 |
| 80 | `inc-kl-r2` | 4.87 | 1.37 | 3.64 | 17.90 |

Incremental golden verification (`cont_id = 37`):

- PyTorch reference (`inc_kl_r2_cons_s6` + `s7`): `72/72` trajectories with 0 step mismatches, `10/10` backspace cases with 0 failures;
- Swift + Core ML INT8 (`ChineseConsensusSlidingDecoderTests`): **`1,990/2,036` (`97.74%`)** per-keystroke Top-1 agreement with PyTorch (gate `>= 95%`), `10/10` backspace rollbacks exact across commit boundaries.

## 3. iPhone 13 Pro real-device evaluation (5 benchmarks)

### 3.1 240-item paired evaluation (120 full + 120 initials, `zh.pauseDelayMs = 0`, 1,920 trials)

| Config | Split (full / initials / all) | Top-1 | `>150 ms` change* | `>100 ms` change* | `Flip ≥1c` | `Flip ≥2c` | `A->B->A` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`rs-p05`, unfrozen) | full / initials / all | 78.3% / 25.0% / 51.7% | 4.2% / 25.0% / 14.6% | 11.7% / 46.7% / 29.2% | 57.29% / 64.98% / 60.21% | 16.11% / 35.78% / 23.58% | 9.04% / 10.60% / 9.62% |
| Baseline (`rs-p05`, 150 ms freeze) | full / initials / all | 77.5% / 20.8% / 49.2% | 4.2% / 30.0% / 17.1% | 11.7% / 50.0% / 30.8% | 57.76% / 65.68% / 60.77% | 16.47% / 35.99% / 23.88% | 8.97% / 10.77% / 9.64% |
| Arm 1 (`rs-p05` + `cons_s6_eos`, unfrozen) | full / initials / all | 78.3% / 21.7% / 50.0% | **0.0% / 0.0% / 0.0%** | 7.5% / 13.3% / 10.4% | 55.61% / 62.50% / 58.23% | 16.67% / 32.70% / 22.76% | 8.35% / 9.04% / 8.61% |
| Arm 1 (`rs-p05` + `cons_s6_eos`, 150 ms freeze) | full / initials / all | 78.3% / 21.7% / 50.0% | **0.0% / 0.0% / 0.0%** | 7.5% / 12.5% / 10.0% | 55.58% / 62.61% / 58.25% | 16.70% / 32.81% / 22.82% | 8.32% / 9.10% / 8.61% |
| Arm 1 (`rs-p05` + `cons_s7_eos`, unfrozen) | full / initials / all | 79.2% / 22.5% / 50.8% | **0.0% / 0.0% / 0.0%** | 7.5% / 18.3% / 12.9% | 56.07% / 62.66% / 58.58% | 17.00% / 33.46% / 23.25% | 8.80% / 8.87% / 8.82% |
| Arm 2 (`inc-kl-r2` + `cons_s6_cb06`, unfrozen) | full / initials / all | 77.5% / 23.3% / 50.4% | **0.0% / 0.0% / 0.0%** | 6.7% / 12.5% / 9.6% | 55.84% / 62.12% / 58.23% | 17.69% / 32.06% / 23.15% | 8.80% / 8.87% / 8.82% |
| Arm 2 (`inc-kl-r2` + `cons_s6_cb06`, 150 ms freeze) | full / initials / all | 77.5% / 23.3% / 50.4% | **0.0% / 0.0% / 0.0%** | 5.8% / 10.8% / 8.3% | 55.84% / 62.23% / 58.27% | 17.69% / 32.17% / 23.19% | 8.80% / 8.93% / 8.85% |
| **Arm 2 (`inc-kl-r2` + `cons_s7_cb06`, unfrozen)** | full / initials / all | **80.0% / 22.5% / 51.2%** | **0.0% / 0.0% / 0.0%** | 8.3% / 13.3% / 10.8% | 56.20% / 62.34% / 58.53% | 18.02% / 32.65% / 23.58% | 8.90% / 9.04% / 8.95% |

*In frozen rows, `>150 ms` / `>100 ms` report the share of late updates intercepted by the deadline.

Exact two-sided McNemar tests:

- 150 ms freeze impact: Baseline `51.7% -> 49.2%` (`+1/−7`, `p = 0.070`; initials `25.0% -> 20.8%`, `+1/−6`, `p = 0.125`); Arm 1 (`s6`) `50.0% -> 50.0%` (`+0/−0`, `p = 1.000`); Arm 2 (`s6`) `50.4% -> 50.4%` (`+0/−0`, `p = 1.000`).
- Practical 150 ms comparisons: `base_f150 -> arm2_s6_f150` `49.2% -> 50.4%` (`+11/−8`; initials `20.8% -> 23.3%`, `+7/−4`); `base_f150 -> arm2_s7` `49.2% -> 51.2%` (`+13/−8`; full `77.5% -> 80.0%`, `+6/−3`); `arm1_s6 -> arm2_s6` initials `21.7% -> 23.3%` (`+5/−3`).

### 3.2 Per-keystroke latency breakdown and 60 ms Rime isolation

| Config | Steps | `extend_prefix` p50/p95 | Tail prefill+`scored` p50/p95 | `score_b16` p50/p95 | E2E p50/p90/p95 | Rime p50/p95 | Rime `≤60 ms` |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| `base_u` | 4,331 | 0.0 / 2.5 ms | 59.3 / 166.8 ms | 9.4 / 14.4 ms | 74.9 / 164.0 / 197.9 ms | 11.5 / 27.9 ms | 99.81% (max 63.1 ms) |
| `arm1_s6_u` | 4,339 | 0.0 / 3.6 ms | 50.6 / 85.8 ms | 9.4 / 13.2 ms | 66.6 / 98.1 / 108.9 ms | 11.3 / 26.0 ms | 99.81% (max 63.1 ms) |
| `arm1_s7_u` | 4,339 | 0.0 / 3.5 ms | 53.2 / 94.0 ms | 9.4 / 13.7 ms | 69.4 / 105.9 / 117.4 ms | 11.3 / 26.1 ms | 99.72% (max 63.1 ms) |
| `arm2_s6_u` | 4,339 | 0.0 / 3.5 ms | 48.6 / 82.1 ms | 9.4 / 13.1 ms | 64.6 / 95.2 / 105.1 ms | 11.3 / 26.3 ms | 99.72% (max 63.2 ms) |
| `arm2_s7_u` | 4,339 | 0.0 / 3.5 ms | 51.2 / 91.2 ms | 9.4 / 13.6 ms | 67.1 / 103.1 / 113.8 ms | 11.3 / 26.0 ms | 99.66% (max 63.2 ms) |

The ~0.2% tail in `60.1–63.2 ms` matches Baseline `asyncAfter` wakeup jitter.

### 3.3 Long-sentence latency capping curve (18 long items, p50 / p95, ms)

| Total syllables | `baseline_full` | `cons_s6` | `cons_s7` | n |
| --- | ---: | ---: | ---: | ---: |
| 2 | 35.3 / 47.3 | 35.9 / 48.1 | 35.9 / 48.2 | 54 |
| 4 | 71.2 / 83.8 | 66.7 / 79.1 | 66.7 / 79.3 | 54 |
| 6 | 104.6 / 126.3 | 89.9 / 106.2 | 91.2 / 112.0 | 55 |
| 7 | 117.9 / 136.1 | 64.3 / 108.9 | 98.8 / 113.9 | 44 |
| 8 | 135.0 / 153.4 | 66.8 / 80.6 | 62.4 / 117.7 | 50 |
| 10 | 166.0 / 189.7 | 87.6 / 113.5 | 76.8 / 98.3 | 45 |
| 12 | 200.9 / 221.4 | 71.9 / 90.3 | 100.3 / 113.4 | 23 |
| 13+ | 223.6 / 288.5 | 73.6 / 106.2 | 68.2 / 110.7 | 86 |

Latency caps flat beyond 6–7 syllables. **`cons_s7_cb06`** is the recommended default (>35 ms headroom below 150 ms, highest 240-item Top-1 at `51.2%`); `cons_s6_cb06` minimizes 100 ms freeze interceptions.

### 3.4 Backspace rollback and continuous thermal / memory stability

- **Backspace rollback**: `10/10` cases across commit boundaries match straight typing exactly (`cont_id = 37`).
- **Continuous 200 s run** (3 rounds × 66 s, 2,832 steps, 99,885 `phys_footprint` samples at 2 ms):

| Round | Duration | Steps | `p50` | `p90` | `p95` | `phys_footprint` peak / mean |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Round 1 | 66.3 s | 944 | 70.4 ms | 95.7 ms | 101.7 ms | 41.49 / 36.27 MiB |
| Round 2 | 66.7 s | 944 | 70.6 ms | 96.0 ms | 102.6 ms | 41.52 / 36.32 MiB |
| Round 3 | 66.8 s | 944 | 70.9 ms | 96.3 ms | 102.5 ms | 41.52 / 36.34 MiB |

Drift is `+0.5 ms` (`p50`) / `+0.8 ms` (`p95`), with single-model peak memory steady at `41.52 MiB`.

## 4. Preregistered test and Standard blind confirmation (2026-12-22 passed)

`inc-kl-r2` + `cons_s7_cb06` (`cont_id = 37`) passed the single-use preregistered confirmation (H1 `Flip ≥1c` `−1,175`, `−1.66` pt, `p = 5.00e-05`; Guards 1–6 all passed), cleared to replace `rs-p05` in Vime and update `Voltline/vimeml-zh-v2` `20m/`. Details: [confirmation report](../reports/zh-inc-kl-r2-confirmation-20261222/report.md).
