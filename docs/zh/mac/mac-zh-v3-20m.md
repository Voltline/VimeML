# `vimeml-zh-v3-20m` (`w6_m9_d384_s2`) Mac Core ML and iPhone 13 Pro Verification

Recorded 2026-12-29. Chinese source: [docs/zh-CN/zh/mac/mac-zh-v3-20m.md](../../../zh-CN/zh/mac/mac-zh-v3-20m.md). All device benchmarks use `development` splits only.

## Mac `kvbatch-v5` Build and Alignment

- **Setup**: macOS `arm64`, Core ML `CPU_ONLY` FP32 compute, symmetric `INT8 block-32` weight compression, `kvbatch-v5` 4-function package (`logits`, `scored`, `score`, `prefix`; `conv_layers = 0`, `has_qkv_conv = false`).
- **BNNS `B > 1` state fix (ported to main)**: `src/vimeml/deployment/zh_v3_coreml.py` replaces `torch.stack(written_convs)` / `written_qkvs` with `torch.cat([t.unsqueeze(0) for t in ...], dim=0)` to avoid a Core ML `CPU_ONLY` (BNNS) bug that zeroes batch rows `1..B-1` on negative-index slices under `stack(axis=0)`, and asserts `batch > 1` vs row-wise `batch = 1` state outputs inside `check_step`.
- **Alignment (`w6_m9_d384_s2`)**:
  - `check`: `st_max <= 3.24e-5`, `kv_max <= 7.44e-5` (gate `< 3e-4`);
  - `fixture`: `step_max <= 2.19e-5`, `score_max <= 2.09e-5`, order `8/8`;
  - Swift Release tests (`ChineseV3W6KVBatchTests`): passed (`conv_layers == 0`, `score fixture max_err <= 1.92e-5`, backspace `20/20`);
  - `search` 125 cases (rescored Top-1 vs FP32): **`124/125`** (`gen 122/125`; single flip `zh-pin-cped-1eb733ea16/mixed`, score diff `0.014`);
  - `incremental` 4 policies × 36 trajectories (`4,072` steps): **`97.23%`** overall agreement (`cons_s6 96.86%`, `cons_s7 97.15%`, `s7_b12_g4 97.05%`, `s6_b12_g4 97.84%`), backspace `20/20`.
- **Mac `p48` (`p50 ms`) and `loadorder` (`score>prefix>scored`, MiB)**: `pp = 2.77`, `ext_1 = 1.05`, `b16 = 3.28`, `b12 = 3.00`, `b10 = 2.72`, `score_b16 = 15.55`, `score_b4 = 5.67`, `after_rounds / peak = 1.9 / 15.4` (all faster/smaller than `v2_inc_kl_r2`: `3.25 / 1.21 / 3.46 / 3.03 / 2.82 / 16.85 / 5.89` and `3.4 / 16.9`).

## iPhone 13 Pro 5-Item Paired Measurements

Single Release build (`zh.pauseDelayMs = 0`, `cont_id = 37`), round-robin across models per item:

| Metric | `v2` × `cons_s7` | `w6_m9_d384_s2` × `cons_s7` | **`w6_m9_d384_s2` × `s7_b12_g4`** | `w6_m10_d320_s1` × `s7_b12_g4` |
| --- | ---: | ---: | ---: | ---: |
| 240-item `f150` Top-1 (full/init) | `120/240` (`50.00%`, `95/25`) | `121/240` (`50.42%`, `95/26`) | **`122/240` (`50.83%`, `95/27`)** | `120/240` (`50.00%`, `92/28`) |
| 150 ms freeze drop (`f150 − u`) | `-1` | `0` | **`0`** | `0` |
| vs `v2` paired (`+/-/p`) | — | `+8/-7` (`1.000`) | **`+9/-7` (`0.804`)** | `+10/-10` (`1.000`) |
| `>150 / >100 ms` mutation rate | `0.4% / 15.0%` | `0.3% / 13.1%` | **`0.1% / 9.0%`** | `0.4% / 12.9%` |
| `e2e p50 / p90 / p95` (ms, `u`) | `70.6 / 107.9 / 119.0` | `69.1 / 105.1 / 116.2` | **`63.6 / 98.2 / 109.0`** | `67.8 / 104.2 / 116.5` |
| `Rime <= 60 ms` | `99.4%` | `99.6%` | **`99.6%`** | `99.4%` |
| `rescoreSkipped` | `0.0%` | `0.0%` | **`13.5%` (`585/4339`)** | `13.1%` (`570/4339`) |
| Long `13+` syl `p50 / p95` (ms) | `62.5 / 102.6` | — | **`60.3 / 95.9`** | `63.8 / 104.6` |
| Device backspace rollback | `20/20` | — | **`20/20`** | `20/20` |
| 3×65s thermal `p50` (R1→R2→R3) | `73.6 → 75.5 → 74.8` | — | **`65.3 → 64.8 → 65.0`** (`−0.3`) | `69.9 → 68.7 → 69.6` |
| 2 ms steady `phys_footprint` peak (`ΔPeak`) | `51.25` (`+40.81 MiB`) | — | **`30.17` (`+19.83 MiB`, `−51.4%`)** | `29.42` (`+19.06 MiB`) |
| Load time (ms) | `621` | — | **`865`** | `936` |

## Selection

`w6_m9_d384_s2` + `s7_b12_g4` beats both deployed `v2` and `w6_m10_d320_s1` across device Top-1, latency (`p50 −7.0 ms`, `p95 −10.0 ms`), long-sentence capping, steady-state memory peak (`−21.08 MiB`, `−51.4%`), thermal drift, and `124/125` INT8 alignment. It advances as the sole `vimeml-zh-v3-20m` candidate to preregistered `r2 test` and `Standard blind` confirmation.

## Decaying-Beam `v3_s7_b12to8_g4` Paired Device Check (2026-12-30)

With the published `w6_m9_d384_s2` weights frozen and unchanged, shrinking the search beam from `12` to `8` after the first expansion step (`tail_beam = 8`, `rescore_top_k = 4`, `rescore_skip_margin = 3.5`) yields:

- **Mac Core ML BNNS `p48` (`scored_step_b12 -> b8`)**: `2.94 -> 2.64 ms` (`2.54 ms` at `p80`, about `10%–14%` faster).
- **iPhone 13 Pro 240-item `f150` paired (`s7_b12_g4 -> s7_b12to8_g4`)**:
  - `rows/key`: `76.6 -> 56.0` (`−26.9%`);
  - `e2e p50 / p95`: `65.2 / 114.4 -> 63.4 / 111.7 ms` (`−1.8 / −2.7 ms`);
  - cold `c20`: `59.5 -> 57.8 ms`;
  - `>100 ms / >150 ms` mutation rate: `10.9% -> 9.6%` / `0.3% -> 0.2%`;
  - 240-item Top-1: `122 -> 120/240` (`+0/−2`, `p = 0.500`);
  - 3×65s thermal R3: `65.1 / 102.2 ms`, `ΔPeak`: `19.38 MiB`, backspace rollback: `20/20`.

This policy adds zero package size or memory overhead and only affects online sliding-window search; it advances to a single-shot preregistered confirmation on `ime-pinyin-zh-colloq-v1-r2` `test` ([confirmation-zh-v3-b12to8-plan.md](../benchmarks/confirmation-zh-v3-b12to8-plan.md)).
