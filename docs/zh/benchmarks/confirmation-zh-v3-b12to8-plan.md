# `vimeml-zh-v3-20m` Decaying-Beam Policy `v3_s7_b12to8_g4` Confirmation Plan

Drafted 2026-12-30 and committed before opening `ime-pinyin-zh-colloq-v1-r2` `test` (preregistered). Chinese registered text: [docs/zh-CN/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md](../../../zh-CN/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md).

## Question

Under the frozen production weights `vimeml-zh-v3-20m` (`w6_m9_d384_s2`, 9L `d=384`, `Q=6/KV=1`, `d_ff=960`, full-rank tied head, `17,776,896` params), can the training-free decaying-beam policy **`v3_s7_b12to8_g4`** (`beam = 12`, shrinking to `tail_beam = 8` after the first expansion step, `rescore_top_k = 4`, `rescore_skip_margin = 3.5`) replace deployed **`v3_s7_b12_g4`** (`beam = 12`, `tail_beam = 0`):

1. On unseen `ime-pinyin-zh-colloq-v1-r2` `test`, does it cut `mean_rows_key` by `>= 20.0%` relative to `v3_s7_b12_g4` while still significantly reducing per-keystroke flips (`Flip ≥1c`) versus pre-stability `rs-p05` (`cons_s7`)?
2. Relative to deployed `v3_s7_b12_g4` and `rs-p05` (`cons_s7`), is there no significant regression in final Top-1 or `Flip ≥1c`, and does the Top-1 delta versus `v3_s7_b12_g4` stay within `>= -0.50` percentage points?

Paired Mac Core ML and iPhone 13 Pro checks are recorded in [mac-zh-v3-20m.md](../mac/mac-zh-v3-20m.md) (`rows/key` `76.6 -> 56.0`, `e2e p50/p95` `65.2/114.4 -> 63.4/111.7 ms`, 240-item `f150` `122 -> 120/240`, `p = 0.500`, backspace `20/20`).

## Registered Identities

| Role | File / Model | SHA256 |
| --- | --- | --- |
| Frozen production weights | `w6_m9_d384_s2-inc` (`vimeml-zh-v3-20m`) | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |
| Descriptive seed 1 | `w6_m9_d384_s1-inc` | `b9aa83c0ba64af4d4ba44936fa7cea3490c812f0c7049b0f563bcff9f812ab46` |
| Inference bundle manifest | `artifacts/releases/vimeml-zh-v3-20m/inference/manifest.json` | `828efcab4ba0495760995b80488cabb5ec498f9012c4296533f75d7207a82ed2` |
| Bundle weights / config | `weights.pt` / `config.json` | `0a44cdfd4e68f9eb284bceea3548fe68d9d9e2beab92ef4db24273ffd5f766c3` / `561d7ca7864831fd76a5fd7c966446d0e85f77dd0bfa2d7880a5ad9d4b8b451a` |
| Golden incremental fixtures | `outputs/vime-fixtures/zh-incremental-v3-20m-w6_m9_d384_s2/` (`meta.json` / `trajectories.jsonl` / `backspace_cases.jsonl`) | `cae544770648514318ebbe327cb876973174c699506b1d33a2531eb451089482` / `08c1539abd9e08d0bd1c7f7f0a29de40730f08de63403d867a2ff77a6950dcd7` / `c32ee3571e63ce19a50f444b4bb57bbfd2f057edfc35bdd6496990c4125e66b7` |
| Tokenizer / readings | Same as `zh-v3-20m-confirmation` | Same locked SHA256s |
| Frozen `colloq-r2` | `outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json` / `test-contexts.jsonl` | `6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630` / `db72f0514bf9d9c3f03486971a1977d54d10f112b55cc27ab110799fdaf8414c` |
| Reused 3rd-opening summary | `outputs/benchmarks/zh-v3-20m-confirmation/run-01/summary.json` | `ae35792452a04fb9297f4121dd8bd9ca7ba079229835fe20a085c788d5c62323` |
| Reused `v3-s2` `v3_s7_b12_g4` | `online-v3-s2-s7-b12-g4-colloq-r2-test/rows.jsonl` | `7abe1462099df6d4e4647e51dba850d5aa0b40a2701719c70354138f01cf29b6` |
| Reused `v3-s2` `v3_cons_s7` | `online-v3-s2-cons-s7-colloq-r2-test/rows.jsonl` | `6c09d4e50cea50ffe00dbba6ca2a0882c2e18eb5ee26d8d18f7d31b79001c8e4` |
| Reused `v3-s1` `v3_s7_b12_g4` | `online-v3-s1-s7-b12-g4-colloq-r2-test/rows.jsonl` | `3540a14ad4b63470e403e6fa5cb2df6ff99be40aa1d2bd41bf07f26faa6d9b9c` |
| Reused 2nd-opening summary | `outputs/benchmarks/zh-inc-kl-r2-confirmation/run-01/summary.json` | `8b8cd2da403ea7db895bf9b51b25c3adfefd0eda6125d1db9203f73ad8353e50` |
| Reused `rs-p05` `cons_s7` | `online-rsp05-cons-s7-colloq-r2-test/rows.jsonl` | `2bab03f2267ee311af34eba0223d9b8e4317d5a4fc862dc53dd7016cb43dca59` |
| Reused `inc-kl-r2` `cons_s7` | `online-inc-kl-r2-cons-s7-colloq-r2-test/rows.jsonl` | `9d3143dd11808118fcb95fdff36c78fecbeb8ec5a14e9ea3867bb8fc79586604` |

## Benchmark Scope (Fourth Opening of `ime-pinyin-zh-colloq-v1-r2` `test` Only)

- Opens **`ime-pinyin-zh-colloq-v1-r2` `test` only** (`797` clusters / `4,710` inputs / `70,843` transitions), marking its fourth opening (prior openings: `rs-p05` 2026-12-08, `inc-kl-r2` 2026-12-22, `vimeml-zh-v3-20m` 2026-12-29).
- `tail_beam = 8` only changes online sliding-window incremental search (`zh_inc_search.py`). Full-utterance generation on `ime-pinyin-zh-v1-r2` `test` and `ime-pinyin-zh-newword-v1` `test` as well as `ime-standard-zh-v1-r1` `blind` pool scoring do not invoke it and remain unopened.

## Hypotheses and Decision Rule

Online parameters: `mode = task, end_mode = cont_or_eos, cont_id = 37, cont_bias = -0.6, max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, warm_tail_syls = 3, hysteresis_eta = 0.6, beam = 12, rescore_top_k = 4, rescore_skip_margin = 3.5`; candidate `v3_s7_b12to8_g4` sets `tail_beam = 8`, baseline `v3_s7_b12_g4` sets `tail_beam = 0`.

Clustered two-sided sign-flip tests (`20,000` permutations, `α = 0.05`):

- **H1a**: `v3-s2` `v3_s7_b12to8_g4` reduces `mean_rows_key` relative to `v3-s2` `v3_s7_b12_g4` by `>= 20.0%`.
- **H1b**: `v3-s2` `v3_s7_b12to8_g4` significantly reduces `Flip ≥1c` vs `rs-p05` (`cons_s7`) (`net_flips < 0` and `p < 0.05`).
- **Guard 1a**: No significant Top-1 drop vs `v3-s2` `v3_s7_b12_g4` (`not (diff < 0 and p < 0.05)`).
- **Guard 1b**: Point-estimate Top-1 delta vs `v3-s2` `v3_s7_b12_g4` satisfies `diff >= -0.50` percentage points.
- **Guard 2**: No significant `Flip ≥1c` increase vs `v3-s2` `v3_s7_b12_g4` (`not (net_flips > 0 and p < 0.05)`).
- **Guard 3**: No significant Top-1 drop vs `rs-p05` (`cons_s7`) (`not (diff < 0 and p < 0.05)`).

Passing all 6 checks clears `tail_beam = 8` for client-side integration without changing model weights.

## Descriptive Metrics and Execution Rules

- Descriptive only: paired comparisons against `v3-s2` `v3_cons_s7` and `inc-kl-r2` `cons_s7`, per-kind (`full`, `mixed`, `initials`) breakdown, `Flip ≥2c`, `A→B→A`, gated `rescore` skip rate, and seed-1 (`w6_m9_d384_s1`) `v3_s7_b12to8_g4` vs `v3_s7_b12_g4`.
- Preflight (before opening `test`): verify committed plan/code and registered SHA256s; reproduce `CONT_ID == 37`, `144/144` golden trajectories, and `20/20` backspace cases (`tail_beam = 0` backward compatibility); on the 36 `v3_s7_b12_g4` development fixture trajectories, confirm `v3_s7_b12to8_g4` cuts `decode_rows` by `>= 20.0%`, and confirm `SnapshotStackDecoder` backspace self-consistency `10/10`.
- Write `outputs/benchmarks/zh-v3-b12to8-confirmation/consumption.json` before opening `test`; store aggregate counts, flags, and cluster IDs only; run once.

## Confirmation Result (2026-12-30, `run-01`)

See [confirmation report](../reports/zh-v3-b12to8-confirmation-20261230/report.md) (`summary.json` SHA256 `1d1696d9…ad79`, `descriptive.json` SHA256 `0da440d3…d5b0`): **`5 / 6` checks passed** (H1a `mean_rows_key` `−25.97%`, H1b `Flip ≥1c` vs `rs-p05` `−634` `p = 0.00035`, Guard 1b `−0.2548 >= −0.50` pt, Guard 2 `Flip ≥1c` vs `b12_g4` `−163` `p = 5.00e-05`, and Guard 3 Top-1 vs `rs-p05` `−1.0403` pt `p = 0.0994` all passed). The sole failed check is Guard 1a (`v3_s7_b12to8_g4` vs `v3_s7_b12_g4` final Top-1 `−0.2548` pt, `+2/−14`, `p = 0.0231`), so strict `decision.passed = false`. `ime-pinyin-zh-colloq-v1-r2` `test` is now marked as opened 4 times (`public-r2` and `newword` remain at 3).
