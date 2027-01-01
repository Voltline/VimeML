# `vimeml-ja-v7-20m` Wave 1 architecture migration record (pure fused MQA `kvbatch-v5`)

> [Chinese version](../../zh-CN/ja/training/training-ja-v7-20m-plan.md)

Wave 1 completed training and development evaluation on 2026-12-31. It keeps the exact `vimeml-ja-v6-20m` corpora (`ja-kana-v1-12k` + `ja-colloq-v1-12k`), tokenizer `ja-unigram-12288` (`61d71460…`), teacher `ja-kana-200m-joint` (`47721ddd…`), and four-stage schedule (`pt 1,081,942` → `read 60,000` → `kd 30,000` → `c40 30,000`), while switching the mobile architecture to pure fused MQA + `RoPE` + `QK-norm` (`tiny_gpt_zh_v3`, `kvbatch-v5` / `VML2`, 0 `ShortConv`, no `qkv_conv`, full-rank tied head).

## 1. Eight-arm development table (`c40`, `λ=1.6`, `beam=16`)

Reference (`ja-v6-20m` 4-seed mean): kana lenient `531.25` (`88.54%`) / exact `439.50` (`73.25%`), colloq lenient `535.00` (`89.17%`) / exact `453.25` (`75.54%`), Standard `517.75`.

| Arm | Tier | Params | kana lenient | kana exact | colloq lenient | colloq exact | Standard | vs v6 s1 (kana len/ex) | vs V4.2 (kana len) | `kv-v5` / `--torch` / `fake-int8` (in/out) | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `jv7_m9_d384_s1` | `flagship_9l` | `17,776,896` | 529 (88.17%) | 436 (72.67%) | 533 (88.83%) | 449 (74.83%) | 515/728 | +0 (p=1.000) / -4 (p=0.529) | +18 (p=0.009) | OK / OK / 124/123 | PASS |
| `jv7_m9_d384_s2` | `flagship_9l` | `17,776,896` | 529 (88.17%) | 442 (73.67%) | 536 (89.33%) | 454 (75.67%) | 521/728 | +0 (p=1.000) / +2 (p=0.854) | +18 (p=0.015) | OK / OK / 124/125 | PASS |
| `jv7_m9_d384_s3` | `flagship_9l` | `17,776,896` | 531 (88.50%) | 444 (74.00%) | 536 (89.33%) | 453 (75.50%) | 520/728 | +2 (p=0.774) / +4 (p=0.507) | +20 (p=0.001) | OK / OK / 125/125 | PASS |
| `jv7_m9_d384_s4` | `flagship_9l` | `17,776,896` | 525 (87.50%) | 438 (73.00%) | 534 (89.00%) | 455 (75.83%) | 525/728 | -4 (p=0.432) / -2 (p=0.868) | +14 (p=0.047) | OK / OK / 123/124 | HOLD |
| **`jv7_m8_d384_s1`** | `speedup_8l` | `16,326,016` | **534 (89.00%)** | **447 (74.50%)** | **539 (89.83%)** | **457 (76.17%)** | **520/728** | +5 (p=0.273) / +7 (p=0.213) | +23 (p=0.002) | OK / OK / 124/124 | PASS |
| `jv7_m8_d384_s3` | `speedup_8l` | `16,326,016` | 528 (88.00%) | 434 (72.33%) | 532 (88.67%) | 452 (75.33%) | 524/728 | -1 (p=1.000) / -6 (p=0.425) | +17 (p=0.011) | OK / OK / 123/123 | PASS |
| `jv7_m9_d384_ff1024_s1` | `capacity_9l_ff1024` | `18,440,448` | 528 (88.00%) | 428 (71.33%) | 533 (88.83%) | 457 (76.17%) | 515/728 | -1 (p=1.000) / -12 (p=0.034) | +17 (p=0.008) | OK / OK / 123/125 | HOLD |
| `jv7_m9_d384_ff1024_s3` | `capacity_9l_ff1024` | `18,440,448` | 533 (88.83%) | 438 (73.00%) | 535 (89.17%) | 451 (75.17%) | 519/728 | +4 (p=0.432) / -2 (p=0.857) | +22 (p=0.001) | OK / OK / 125/125 | PASS |

## 2. Tier means

| Tier | Arms | kana lenient | kana exact | colloq lenient | colloq exact | Standard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `flagship_9l` | 4 | 528.50 (88.09%) | 440.00 (73.34%) | 534.75 (89.12%) | 452.75 (75.46%) | 520.25 |
| `speedup_8l` | 2 | 531.00 (88.50%) | 440.50 (73.41%) | 535.50 (89.25%) | 454.50 (75.75%) | 522.00 |
| `capacity_9l_ff1024` | 2 | 530.50 (88.41%) | 433.00 (72.16%) | 534.00 (89.00%) | 454.00 (75.67%) | 517.00 |

Handed off `jv7_m9_d384_s3`, `jv7_m8_d384_s1`, and `jv7_m9_d384_ff1024_s3`; after Mac and iPhone 13 Pro evaluation ([report](../mac/mac-ja-v7-20m.md)), **`jv7_m8_d384_s1`** was selected for the preregistered `test` confirmation.
