# `vimeml-ja-v7-20m` Mac Core ML `kvbatch-v5` and iPhone 13 Pro evaluation

> [Chinese version](../../zh-CN/ja/mac/mac-ja-v7-20m.md)

Recorded 2027-01-01. Three Wave 1 pure fused-MQA (`tiny_gpt_zh_v3`, `kvbatch-v5` / `VML2`, `fp32kv`, `INT8 block-32`, `CPU_ONLY`) candidates were validated on Mac Core ML and paired against `ja_v6_20m` on an iPhone 13 Pro in one Release `-O` build (development and fixtures only; no `test` or `blind`).

## 1. Mac Core ML `kvbatch-v5` alignment, 125-case search and size

| Arm | `stateless / traced_kv` `max_abs` | `kv_src / kv_int8` `max_abs` | `fixture` (`step/score`, order) | `search` 125 (`shown / rescored`) | `max_final_diff` | Mac `p50_search / p50_score` | `.mlmodelc` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `jv7_m9_d384_s3` | `3.77e-5 / 3.72e-5` | `4.26e-5 / 3.89e-5` | `1.47e-5 / 2.39e-5`, `8/8` | `125/125` / `125/125` | `1.406` | `69.9 / 30.4 ms` | `20.43 MiB` (`21,424,305 B`) |
| **`jv7_m8_d384_s1`** | `3.24e-5 / 3.53e-5` | `4.10e-5 / 3.24e-5` | `1.43e-5 / 3.13e-5`, `8/8` | `124/125` / `122/125` | `1.724` | `60.1 / 27.6 ms` | **`18.74 MiB` (`19,647,544 B`)** |
| `jv7_m9_d384_ff1024_s3` | `3.15e-5 / 5.15e-5` | `1.43e-4 / 5.58e-5` | `2.50e-5 / 2.00e-5`, `8/8` | `125/125` / `123/125` | `0.973` | `66.5 / 31.1 ms` | `21.14 MiB` (`22,171,597 B`) |

- Flip IDs (development only): `jv7_m9_d384_s3` none; `jv7_m8_d384_s1` `shown` 1 (`ajimee:ime-kana-ja-v1-development-jmultiwoz-0114`, `0.361`), `rescored` 3 (`jmultiwoz-0114`, `wrime-0288` `1.724`, `wrime-0326` `0.649`); `jv7_m9_d384_ff1024_s3` `shown` 0, `rescored` 2 (`wrime-0249` `0.634`, `jmultiwoz-0046` `0.568`).
- Script fix: the checked-in `scripts/ja/deployment/coreml_ja_v7_20m.py` wraps `coreml_zh_v3.run_fixture_arm` with `run_fixture_arm_ja` so `bundle_dir` is redirected and restored cleanly in `stage_fixture` and `stage_run_all`.

## 2. Mac `latency-p48 / p80` (`p50`, ms) and `loadorder`

| Model | `p48 pp` | `p48 ext1` | `p48 b16` | `p48 b12` | `p48 sc16` | `p48 sc4` | `p80 pp` | `p80 b12` | `p80 sc16` | `p80 sc4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_v6_20m` (`9L Q6:KV6`) | `3.38` | `1.17` | `3.34` | `3.14` | `16.83` | `6.10` | `4.42` | `3.12` | `17.40` | `6.04` |
| `jv7_m9_d384_s3` (`9L Q6:KV1`) | `2.64` | `1.05` | `3.27` | `3.01` | `15.24` | `5.59` | `3.77` | `2.85` | `15.90` | `5.49` |
| **`jv7_m8_d384_s1`** (`8L Q6:KV1`) | `2.32` | `0.88` | `2.77` | `2.64` | `14.43` | `4.98` | `3.72` | `2.72` | `14.70` | `5.19` |
| `jv7_m9_d384_ff1024_s3` | `3.20` | `1.07` | `3.25` | `2.96` | `16.30` | `5.97` | `4.40` | `3.08` | `16.50` | `6.14` |

`loadorder` (`score>prefix>scored` 3 runs, MiB): `ja_v6_20m` `[46.3, 16.9, 16.9]`, `jv7_m9_d384_s3` `[47.3, 15.4, 15.4]`, `jv7_m8_d384_s1` `[42.2, 42.1, 15.3]`, `jv7_m9_d384_ff1024_s3` `[48.1, 15.5, 15.4]`; other 3 orders steady-state peaks `15.0–15.5 MiB` (vs `v6` `15.9–16.7 MiB`).

## 3. iPhone 13 Pro paired evaluation

### 125-case development latency & Swift INT8 parity

| Model | Swift parity (`shown / rescored`) | vs `v6` (`shown / gen`) | `rerank` `p50 / p90 / p95` (ms) | `rerank <=60 ms` | `generateAndMerge` `p50 / p90 / p95` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ja_v6_20m` | baseline | `125 / 125` | `33.70 / 58.81 / 70.86` | `90.8%` | `158.56 / 293.62 / 361.24` |
| `jv7_m9_d384_s3` | `125/125` / `125/125` | `111 / 100` | `31.69 / 54.57 / 66.25` (`-6.0%`) | `93.3%` | `144.04 / 259.65 / 314.56` (`-9.2%`) |
| **`jv7_m8_d384_s1`** | `124/125` / `122/125` | `108 / 99` | **`28.97 / 50.05 / 60.77` (`-14.0%`)** | **`94.1%`** | **`129.49 / 233.50 / 282.68` (`-18.3%`)** |
| `jv7_m9_d384_ff1024_s3` | `125/125` / `123/125` | `113 / 100` | `36.40 / 62.22 / 75.34` (`+8.0%`) | `87.4%` | `159.92 / 288.71 / 344.85` (`+0.9%`) |

Swift flip IDs matched Mac Core ML Python identically.

### Isolated 2 ms `phys_footprint` & 3×65s sustained typing

| Model | `after_scored` | `peak / ΔPeak` | 3×65s `rerank p50` (B1→B3) | 3×65s `pause p50` (B1→B3) | 3×65s `rerank <=60 ms` | `end_mb / ΔPeak` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_v6_20m` | `69.5 MiB` | `91.8 / 48.7 MiB` | `25.64 → 26.99 ms` (`+5.3%`) | `121.75 → 125.80 ms` (`+3.3%`) | `99.9% → 99.8%` | `45.3 / 43.7 MiB` |
| **`jv7_m8_d384_s1`** | **`51.5 MiB`** | **`78.7 / 35.5 MiB` (`-13.2`)** | **`21.75 → 23.05 ms` (`+6.0%`)** | **`99.39 → 104.91 ms` (`+5.6%`)** | **`100% → 100%`** | **`34.9 / 35.5 MiB`** |
| `jv7_m9_d384_s3` | `55.3 MiB` | `83.2 / 39.6 MiB` (`-9.1`) | `23.96 → 25.39 ms` (`+6.0%`) | `109.07 → 115.46 ms` (`+5.9%`) | `100% → 100%` | `35.0 / 39.3 MiB` |
| `jv7_m9_d384_ff1024_s3` | `50.3 MiB` | `83.0 / 39.5 MiB` (`-9.2`) | skipped (rejected) | skipped (rejected) | — | — |

## 4. Decision

- Reject `jv7_m9_d384_ff1024_s3` (`rerank p50` `+8.0%` slower than `ja_v6_20m`).
- Advance **`jv7_m8_d384_s1`** (`TinyJapaneseV7M8D384S1KVBatchV5FP32KVINT8.mlmodelc`, `18.74 MiB`) to the single preregistered `test` confirmation; retain `jv7_m9_d384_s3` only as fallback.
