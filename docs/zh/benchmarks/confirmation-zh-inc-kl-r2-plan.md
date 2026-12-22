# `inc-kl-r2` test and Standard blind confirmation plan (replacing `rs-p05` as `vimeml-zh-v2-20m`)

Drafted 2026-12-22 and committed before opening any `test` or `blind` split for `inc-kl-r2` (preregistered). The Chinese version, [docs/zh-CN/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md](../../zh-CN/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md), is the reference text.

## Question

Can `inc-kl-r2` (`r2-kl-w15-lr12`, step 4,000) from the [incremental stability post-training plan](../training/training-zh-incremental-stability-plan.md), paired with single-branch consensus sliding decoding (default `cons_s7`), replace the deployed `rs-p05` as `vimeml-zh-v2-20m`?

1. On unseen `ime-pinyin-zh-colloq-v1-r2` test inputs, does online sliding decoding reduce keystroke character flips (`Flip ≥1c`) significantly compared with `rs-p05`?
2. On online final Top-1, full-decode Top-1 (colloquial r2, public r2, new-word B/o), and `ime-standard-zh-v1-r1` blind full-pinyin reranking, is there no significant regression, while retaining the significant new-word reuse gain over `colloq-c40`?

Mac and iPhone 13 Pro device validation has passed ([mac-zh-v2-20m-inc-kl-r2.md](../mac/mac-zh-v2-20m-inc-kl-r2.md)).

## Models and registered SHA256s

| Role | Model | SHA256 |
| --- | --- | --- |
| Candidate | `inc-kl-r2` (`r2-kl-w15-lr12`, step 4,000) | `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54` |
| Baseline (deployed) | `rs-p05` | `31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc` |
| Historical reference | `colloq-c40` | `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027` |
| Rerank baseline | `vimeml-tiny-zh-v1` (`12k-fresh-s1`) | `44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4` |
| Descriptive replica | `inc-kl-r2-s2` (seed 2) | `a65b643f66b30b94fa8817509f62dd2b661b5d28ef8083887eb4ec7963786f80` |

Additional locked files: `outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json` (`6018542b…7630`), `outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2/manifest.json` (`1561cfbc…750e`), `outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2/manifest.json` (`6084a42f…531c`), `outputs/benchmarks/ime-standard-zh-v1/frozen-r1/manifest.json` (`6b9d0a66…b701`), and `artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference/manifest.json` (`e820574a…b287`).

## Test splits (second opening of r2)

- `ime-pinyin-zh-colloq-v1-r2` test (797 sentences / 4,710 inputs), `ime-pinyin-zh-v1-r2` test (564 sentences / 3,372 inputs), and `ime-pinyin-zh-newword-v1` test (B: 156 clusters / 934 inputs, o: 157 clusters / 934 inputs) were first opened on 2026-12-08 for `rs-p05`; this is their **second opening**, using the deployed `rs-p05` as baseline.
- `rs-p05` and `colloq-c40` full-decode r2 test rows are reused directly from SHA256-locked files in `outputs/benchmarks/zh-newword-reuse-confirmation/run-01/`.
- `ime-standard-zh-v1-r1` blind full-pinyin (1,445 items) is scored directly through `score_standard_ime_zh.py --blind-plan`.

## Hypotheses and decision rule

Full decoding uses `mode = task, beam = 16, topk = 10, λ = 1.6, prior = self`. Primary online decoding is `cons_s7` (`max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, hysteresis_eta = 0.6`): `rsp05_cons_s7` (`end_mode = eos`) vs `inc_kl_r2_cons_s7` (`end_mode = cont_or_eos, cont_id = 37, cont_bias = -0.6`).

Paired tests are two-sided sentence-cluster sign-flip tests (20,000 permutations, α = 0.05); Standard blind uses exact two-sided McNemar (α = 0.05).

- **Primary H1**: on `ime-pinyin-zh-colloq-v1-r2` test (797 sentences / 4,710 inputs, aligned 1-to-1 without deduplication), online `cons_s7` keystroke flips (`Flip ≥1c`) decrease significantly (`net_flips < 0` and `p < 0.05`).
- **Guards 1–6** (all required):
  1. `ime-pinyin-zh-colloq-v1-r2` test online `cons_s7` final Top-1 vs `rs-p05`: no significant drop;
  2. `ime-pinyin-zh-colloq-v1-r2` test full-decode self-rescored Top-1 vs `rs-p05`: no significant drop;
  3. `ime-pinyin-zh-v1-r2` test full-decode self-rescored Top-1 vs `rs-p05`: no significant drop;
  4. `ime-pinyin-zh-newword-v1` test `B` subset full-decode self-rescored Top-1: no significant drop vs `rs-p05` AND remains significantly above `colloq-c40` (`diff > 0` and `p < 0.05`);
  5. `ime-pinyin-zh-newword-v1` test `o` subset full-decode self-rescored Top-1 vs `rs-p05`: no significant drop;
  6. `ime-standard-zh-v1-r1` blind full-pinyin rerank Top-1: no significant drop vs `vimeml-tiny-zh-v1` or `rs-p05`.

**Verdict**: passing H1 and Guards 1–6 clears `inc-kl-r2` (default `cons_s7_cb06`) to replace `rs-p05` as `vimeml-zh-v2-20m`.

## Descriptive metrics (no decisions)

- `ime-pinyin-zh-colloq-v1-r2` test online `cons_s6` (`rsp05_cons_s6` vs `inc_kl_r2_cons_s6`) and `inc-kl-r2-s2` (`cons_s7`);
- `inc-kl-r2-s2` full-decode on all three r2 tests and Standard blind (`full`, `abbrev`);
- paired tables vs `colloq-c40`;
- `r2` `development` full-decode summary tables.

## Preflight and single-run procedure

1. Verify plan and runner code are committed and unmodified, and all registered SHA256s match.
2. Preflight (without opening `test` or `blind`): verify `CONT_ID == 37`, `src/vimeml/deployment/zh_inc_search.py` reproduces `72/72` trajectories and `10/10` backspace cases, and regenerated `inc-kl-r2` dev runs match judged rows (`flips <= 0.5%`, `|ΔTop-1| <= 0.2 pt`).
3. Write `outputs/benchmarks/zh-inc-kl-r2-confirmation/consumption.json`, open the r2 test splits and Standard blind once, and write `summary.json` and `descriptive.json` (aggregate numbers and cluster IDs only; no test/blind text or candidates).
4. Run once; never rerun to alter outcomes.

## Confirmation result (2026-12-22, `run-01` passed)

Executed once at `55cebc0`, passing preflight, H1, and Guards 1–6 (`summary.json` SHA256 `8b8cd2da…3e50`): `colloq-r2` test online `cons_s7` `Flip ≥1c` dropped from `19,113` (`26.98%`) to `17,938` (`25.32%`, `net = −1,175`, `−1.66` pt, `p = 5.00e-05`), final Top-1 moved `39.19% → 39.94%` (`+0.74` pt, `p = 0.0504`), and all full-decode `r2` and `Standard blind` (`1,367/1,445 = 94.60%`) guards passed. Full tables and cluster IDs: [confirmation report](../reports/zh-inc-kl-r2-confirmation-20261222/report.md).
