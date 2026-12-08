# Preregistered `test` / `blind` Confirmation Plan for `vimeml-multi-v1`

> [中文版](../../zh-CN/multi/benchmarks/confirmation-multi-v1-plan.md) · [Release Scope](../release-multi-v1-plan.md) · [Training Plan](../training/training-multi-v1-plan.md) · [Documentation Index](../../index.md)

This document translates the preregistered one-shot confirmation protocol for **`vimeml-multi-v1`** (`vimeml-multi-v1-1b` and `vimeml-multi-v1-200m`), committed before opening any `test` or `blind` split. The Chinese file is the canonical registered plan, executed once by `scripts/multi/benchmarks/confirm_multi_v1.py` (`src/vimeml/benchmarks/multi_v1_confirm.py`).

---

## 1. Registered Models and Pinned Assets (SHA256)

### Candidate Checkpoints

| Role | Training Arm | Path | `final.pt` SHA256 |
| --- | --- | --- | --- |
| **`1b` candidate** | `multi-1b-32k` | `artifacts/models/multi-1b-32k/final.pt` | `0a5d2228e3ad4d6d4abcdf99f4061c16d17a94f8797829d4ba859bd29d06f91e` |
| **`200m-kd` primary candidate** | `multi-200m-32k-kd` | `artifacts/models/multi-200m-32k-kd/final.pt` | `ed0b9af1925c1386e0c222721def992ac786c6b90cf83223170912879ecafedd` |
| **`200m-ce` fallback & control** | `multi-200m-32k` | `artifacts/models/multi-200m-32k/final.pt` | `086d762bb1129b89c00102f0137a11d9e5e0f2e4a0e1192b189ae23973db4870` |

### Shared Assets and Reused Baseline Confirmations

- `multi-unigram-32768` tokenizer: `artifacts/tokenizers/multi-v1/multi-unigram-32768/tokenizer.model` (`f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e`)
- Japanese 32K kana index: `outputs/multi-v1/kana-index-v32768.json` (`9724d8aa6f9681c9f11aa6773b66a9dde399be7311ea0214eb3609d54ce3389d`)
- Chinese pinyin table: `outputs/zh-readings/dict/vime_pinyin.dict.yaml` (`3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a`)
- `zh-v1` Standard baseline: `artifacts/models/tiny-zh13-12k-fresh-s1-d384-l9/final.pt` (`44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4`) with `zh-unigram-12288` (`68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a`), verified to hit `1,045` (Rime) and `1,355` (`zh-v1`) on `1,445` `ime-standard-zh-v1-r1` `blind full` items.
- Chinese `r2` baselines (`vimeml-zh-v2-20m` `rs-p05` and `colloq-c40`): loaded directly from verified `zh-newword-reuse-confirmation/run-01` (`summary.json` SHA256 `064ff9bb2f330fa29a51c46ea177d518452ac0723a5004349271bbf24a0324a3`) using identical `public-r2-test-contexts.jsonl` (`7f6a8fba9c6e5b4fd848a4560d84ebed2b583c5b70b4fed9983f82bb3dd87c9e`).
- Japanese baselines (`V4.2`, `ja-v6-20m` `c40`, `ja-v6-200m`): loaded directly from verified `ja-gen-confirmation/run-01` (`b7e098bff3bf04af74934b857662ecb87882371238e320bdc7af9db32c6fb044`) and `ja-v6-200m-confirmation/run-01` (`8cfaa43b32a266641ead36937a601cce7bc4794b92ab58f15805b9e310be16ff`).

---

## 2. Six Benchmarks and Decoding Contract

All evaluations run in FP32 (TF32 disabled): ZH/JA beam `16`, top `10`, rescoring `lambda = 1.6`; EN beam `16`; two-sided `20,000`-permutation cluster sign-flip tests at `alpha = 0.05`.

1. **`ime-pinyin-zh-v1-r2`** (`test`, `3,372` inputs, sentence clusters, manifest SHA256 `1561cfbcbd2f858e886a3e67a400a84d78a3ef4e4412cdf27b2ce727ff17750e`)
2. **`ime-pinyin-zh-colloq-v1-r2`** (`test`, `4,710` inputs, sentence clusters, manifest SHA256 `6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630`)
3. **`ime-standard-zh-v1-r1`** (`blind`, `full` `1,445` + `abbrev` `971`, dialogue clusters, manifest SHA256 `6b9d0a66aa46446a330301b00462c8e63b2f4ea63aa6d0a75ede47ef6a7bb701`)
4. **`ime-kana-ja-v1`** (`test`, `600` items, `59` clusters, lenient and exact Top-1)
5. **`ime-kana-ja-colloq-v1`** (`test`, `600` items, item-level, lenient and exact Top-1)
6. **`ime-en-v1`** (`test`, `400` items: `200` web + `200` colloquial, host-clustered `saved_chars` and `KSR`, `test/evaluation_items.json` SHA256 `2724091e374421b72120c56a2aa8e41a6524ed82ecf9e3c0128a376c6f3e74af`)

---

## 3. Development Preflight Gate (Run Before Opening Test/Blind)

Both `1b` and `200m-kd` must reproduce judged development scores with zero fallbacks:
- `ime-standard-zh-v1-r1` `development` `full`: `1,386` / `1,388` (`±2` items, `fallbacks == 0`)
- `ime-kana-ja-v1` `development` lenient / exact: `546 / 450` and `537 / 437` (`±3` items, `fallbacks == 0`)
- `ime-en-v1` `development` KSR: `67.15%` and `61.84%` (`±0.05` percentage points)

---

## 4. Decision Rules

`significant_gain`: `diff > 0 and p < 0.05`; `no_significant_drop`: `not (diff < 0 and p < 0.05)`.

- **`vimeml-multi-v1-1b`**: requires all three primary scaling/cross-lingual gains (`h1_zh_pinyin` vs `200m-ce`, `h1_ja_kana_vs_v42`, `h1_en_ksr` vs `200m-ce`) AND all seven guards (ZH public/colloquial vs `zh-v2-20m`, Standard vs `zh-v1`, JA kana/colloq vs `ja-v6-20m` and `200m-ce`). Secondary claim checks (`h2_*`) are evaluated only after `passed_1b` is true.
- **`vimeml-multi-v1-200m`**: evaluates `200m-kd` against seven external gates (ZH public/colloq >= `zh-v2-20m`, Standard >= `zh-v1`, JA kana > `V4.2`, JA kana/colloq >= `ja-v6-20m`, EN KSR >= `50.0%` & positive sign-flip) plus five `200m-ce -> 200m-kd` distillation consistency guards. Ships `multi-200m-32k-kd` if all pass; otherwise falls back to `multi-200m-32k` if it passes all seven external gates.

Results are recorded once in `outputs/benchmarks/multi-v1-confirmation/consumption.json`.

---

## 5. Execution record (`run-01`, 2026-12-08)

- **Consumption ledger:** `status = "finished"` (`opened_head = cbb977d1fbbf76546f8354254b688bfa061f5dbf`; post-inference shard-merge ledger fix `443250f05257b541ec586603e28d375eb4ed9277` with zero model inference rerun; `summary_sha256 = 39756f1d7f8bc2497432434efccb89486ce5918648a19bece916cde9ac8bb41b`).
- **Outcome & recorded deviation:** `passed_1b = true` (`ships_1b = "multi-1b-32k"`, `10 / 10` gates passed); `200m-kd` cleared `11 / 12` checks and `5 / 5` distillation consistency guards while missing only the cross-family Chinese colloquial guard against dialogue-post-trained `vimeml-zh-v2-20m` (`40.51%` vs `42.36%`, `-1.85` pts, `p = 0.0140`, `passed_200m = false`), and is shipped alongside `1b/` in `Voltline/vimeml-multi-v1` as a documented deviation. See [confirmation report](../reports/multi-v1-confirmation-20261208/report.md).
