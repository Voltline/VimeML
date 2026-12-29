# `vimeml-zh-v3-20m` (`w6_m9_d384_s2`) test and Standard blind confirmation plan

Drafted 2026-12-29 and committed before opening any `test` or `blind` split (preregistered). Chinese registered text: [docs/zh-CN/zh/benchmarks/confirmation-zh-v3-20m-plan.md](../../../zh-CN/zh/benchmarks/confirmation-zh-v3-20m-plan.md).

## Question

Can `w6_m9_d384_s2` (9L `d=384`, `Q=6/KV=1`, `d_ff=960`, `RoPE + QK-norm`, `17,776,896` params, 0 `ShortConv`) selected by [Wave 6](../training/training-zh-v3-20m-plan.md) with default gated policy `s7_b12_g4` (and `cons_s7` checked in parallel) replace deployed `vimeml-zh-v2-20m` (`inc-kl-r2`) as `vimeml-zh-v3-20m`:

1. On unseen `ime-pinyin-zh-colloq-v1-r2` test, do both `cons_s7` and `s7_b12_g4` significantly reduce per-keystroke character flips (`Flip ≥1c`) versus pre-stability `rs-p05` (`cons_s7`)?
2. On same-policy `cons_s7`, default gated `s7_b12_g4`, full-decode (`colloq-r2`, `public-r2`, `newword B/o`), and `ime-standard-zh-v1-r1` blind full-pinyin rerank, is there no significant regression while keeping the new-word reuse gain over `colloq-c40`?

Mac Core ML `kvbatch-v5` alignment and iPhone 13 Pro 5-item checks already passed ([mac-zh-v3-20m.md](../mac/mac-zh-v3-20m.md)).

## Registered Identities

| Role | Model | SHA256 |
| --- | --- | --- |
| Candidate | `w6_m9_d384_s2-inc` (`vimeml-zh-v3-20m`) | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |
| Deployed baseline | `inc-kl-r2` (`vimeml-zh-v2-20m`) | `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54` |
| Pre-stability baseline | `rs-p05` | `31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc` |
| Historical control | `colloq-c40` | `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027` |
| Rerank baseline | `vimeml-tiny-zh-v1` (`12k-fresh-s1`) | `44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4` |
| Descriptive seed 1 | `w6_m9_d384_s1-inc` | `b9aa83c0ba64af4d4ba44936fa7cea3490c812f0c7049b0f563bcff9f812ab46` |

Release inference bundle: `artifacts/releases/vimeml-zh-v3-20m/inference/manifest.json` (`828efcab…82ed2`), `weights.pt` (`0a44cdfd…66c3`), `config.json` (`561d7ca7…451a`). Golden incremental fixtures: `outputs/vime-fixtures/zh-incremental-v3-20m-w6_m9_d384_s2/` (`meta.json` `cae54477…9482`, `trajectories.jsonl` `08c1539a…dcd7`, `backspace_cases.jsonl` `c32ee357…66b7`).

## Test Splits (Third Opening of `r2`)

- Third opening of `ime-pinyin-zh-colloq-v1-r2` test (`797` / `4,710`), `ime-pinyin-zh-v1-r2` test (`564` / `3,372`), and `ime-pinyin-zh-newword-v1` test (`B` `156` / `934`, `o` `157` / `934`) for the third-generation mobile architecture upgrade (prior openings: `rs-p05` on 2026-12-08, `inc-kl-r2` on 2026-12-22).
- Reuses SHA256-locked `inc-kl-r2`, `rs-p05`, and `colloq-c40` per-item rows from `outputs/benchmarks/zh-inc-kl-r2-confirmation/run-01/` (`summary.json` `8b8cd2da…3e50`) and `outputs/benchmarks/zh-newword-reuse-confirmation/run-01/`.
- Re-scores `ime-standard-zh-v1-r1` blind full pinyin (`1,445` items) uniformly with `score_standard_ime_zh.py --blind-plan`.

## Hypotheses and Decision Rule

Full decode uses `mode = task, beam = 16, topk = 10, λ = 1.6, prior = self`. Online sliding uses `cont_id = 37, cont_bias = -0.6, max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, hysteresis_eta = 0.6`; `v3_cons_s7` uses `beam = 16` and default `v3_s7_b12_g4` uses `beam = 12, rescore_top_k = 4, rescore_skip_margin = 3.5`.

Clustered two-sided sign-flip tests (`20,000` permutations, `α = 0.05`) on pinyin sets; exact two-sided McNemar (`α = 0.05`) on Standard blind.

- **H1** (both required): On `colloq-r2` test, both `v3_cons_s7` and `v3_s7_b12_g4` reduce `Flip ≥1c` vs `rs-p05` (`cons_s7`) with `net_flips < 0` and `p < 0.05`.
- **Guards 1–7** (all required):
  1. `colloq-r2` test online `v3_cons_s7` vs `inc-kl-r2` (`cons_s7`): no significant Top-1 drop AND no significant `Flip ≥1c` increase;
  2. `colloq-r2` test online `v3_s7_b12_g4`: no significant Top-1 drop vs `rs-p05` (`cons_s7`), AND Top-1 delta vs `inc-kl-r2` (`cons_s7`, beam 16) `>= -1.5` pt;
  3. `colloq-r2` test full decode Top-1: no significant drop vs `inc-kl-r2`;
  4. `public-r2` test full decode Top-1: no significant drop vs `inc-kl-r2`;
  5. `newword` test `B` full decode Top-1: no significant drop vs `inc-kl-r2` AND significantly above `colloq-c40` (`diff > 0, p < 0.05`);
  6. `newword` test `o` full decode Top-1: no significant drop vs `inc-kl-r2`;
  7. `Standard blind` full-pinyin Top-1: no significant drop vs `vimeml-tiny-zh-v1` AND no significant drop vs `inc-kl-r2`.

Passing H1 and Guards 1–7 clears `w6_m9_d384_s2` (`s7_b12_g4`) for release as `vimeml-zh-v3-20m` in `Voltline/vimeml-zh-v3` and merge into `Vime`.

## Descriptive & Execution Rules

- Descriptive only: `v3_cons_s6`, `v3_s6_b12_g4`, seed-1 `w6_m9_d384_s1`, Standard `abbrev` blind (`964`), and `r2` `development` tables.
- Preflight (before opening `test`/`blind`): verify committed plan/code and registered SHA256s, reproduce `144/144` trajectories and `20/20` backspace cases (`CONT_ID == 37`), and regenerate `w6_m9_d384_s2` on `newword-v1` and `colloq-v1-r1` development (flips ≤ `0.5%`, `|ΔTop-1| ≤ 0.2 pt`).
- Write `outputs/benchmarks/zh-v3-20m-confirmation/consumption.json` before opening `test`/`blind`; save aggregate metrics and cluster IDs only; run once.

## Confirmation Result (2026-12-29, `run-01`)

See [confirmation report](../reports/zh-v3-20m-confirmation-20261229/report.md) (`summary.json` SHA256 `ae357924…62323`, `descriptive.json` SHA256 `84f0954d…20803`): **`12 / 13` checks passed** (`10 / 10` non-`g4` checks covering same-policy `v3_cons_s7`, full decode, new-word reuse, and Standard blind passed; `2 / 3` `v3_s7_b12_g4` checks passed). The single failed check is Guard 2b (`v3_s7_b12_g4` vs `inc-kl-r2` `cons_s7` online Top-1 `−1.5287` pt, `0.0287` pt outside the `−1.50` pt non-inferiority margin, `p = 0.0125`), so strict `decision.passed = false`. The `r2` test splits are now marked as opened 3 times.
