# `vimeml-ja-v7-20m` test confirmation plan (preregistered)

> [Chinese version](../../zh-CN/ja/benchmarks/confirmation-ja-v7-20m-plan.md) (reference text)

Drafted 2027-01-01. The plan counts as registered only once it and the execution code are committed; until then `jv7_m8_d384_s1-c40` is not run on the `ime-kana-ja-v1` or `ime-kana-ja-colloq-v1` test split. Release gate principles are in the [v7 release scope](../release-ja-v7-plan.md#release-gates).

The entry point is [confirm_ja_v7_20m.py](../../../scripts/ja/benchmarks/confirm_ja_v7_20m.py), with fixed constants in [ja_v7_20m_confirm.py](../../../src/vimeml/benchmarks/ja_v7_20m_confirm.py). Search, merging and scoring match the [v6-20m](confirmation-ja-gen-plan.md) and [v6-200m](confirmation-ja-v6-200m-plan.md) confirmations (`kana_gen_ja.evaluate_arm`, constants from `ja_gen_confirm`).

## Questions

`jv7_m8_d384_s1-c40` migrates mobile Japanese generation from `tiny_gpt_zh13` MHA (`kvbatch-v4`) to pure fused MQA + `RoPE` + `QK-norm` (`tiny_gpt_zh_v3`, `kvbatch-v5` / `VML2`, 0 `ShortConv`, no `qkv_conv`, full-rank tied head). Selected as the sole primary candidate after Wave 1 development screening and Mac / iPhone 13 Pro paired evaluation ([training record](../training/training-ja-v7-20m-plan.md), [Mac & device report](../mac/mac-ja-v7-20m.md)), it asks on test:

- Is its `ime-kana-ja-v1` test lenient Top-1 above the V4.2 deployment (AzooKey N-best 20 + V4.2 rerank)?
- Is its lenient Top-1 significantly below `vimeml-ja-v6-20m` (`colloq-c40`) on either test split?
- Is its kana test lenient Top-1 significantly above `vimeml-ja-v6-20m`?

## Models

| Role | Model | Checkpoint SHA256 |
| --- | --- | --- |
| Candidate | `vimeml-ja-v7-20m`: `jv7_m8_d384_s1-c40` (`configs/ja/v7_w1/c40-jv7_m8_d384_s1.toml`, 8L `d=384` `Q=6/KV=1` `d_ff=960`, `16,326,016` params) | `d1f5b8c651c5b3395921b772e31c38e9015acf0437f10b1ed19c7805644bebd5` |
| Baseline (H1) | V4.2 reranking, from v6-20m confirmation `run-01` rows | (V4.2 `0e83ea74…`, not rerun) |
| Guards and H2 | `vimeml-ja-v6-20m` (`colloq-c40`), from v6-20m confirmation `run-01` rows | (`19b04ddfe0f98041ffe50511cab9d64d2f2a20b2918f5e78cc78c0768981d15f`, not rerun) |

Settings stay identical to v6: tokenizer `ja-unigram-12288` (`61d71460…`), candidate index `b60c485d…`, constrained beam 16 bucketed by key position, top 10, merged with AzooKey N-best 20 and ranked by `gen + 1.6 × lm` using self scores, FP32, TF32 off.

Fallback arm `jv7_m9_d384_s3` is not evaluated on test under this plan; it would require a separate decision only if `jv7_m8_d384_s1` fails the gate.

## Test sets

Third opening of both splits (after v6-20m and v6-200m on 2026-11-28), run once:

- **`ime-kana-ja-v1` test**: 600 items (WRIME 400 + JMultiWOZ 200, 59 author / dialogue clusters), pool manifest `b11df321…`.
- **`ime-kana-ja-colloq-v1` test**: 600 colloquial spans, pool manifest `667e12ce…`.

## Hypotheses and decision

Two-sided, α = 0.05; cluster sign-flip on kana test, item-level pairing on colloquial test.

- **H1 (primary)**: kana test, V4.2 → `jv7`, lenient Top-1, diff > 0 and p < 0.05.
- **Guards** (both required): neither kana nor colloquial test shows `vimeml-ja-v6-20m` → `jv7` lenient Top-1 diff < 0 with p < 0.05.
- **H2** (fixed sequence after H1, claim only): kana test, `vimeml-ja-v6-20m` → `jv7`, lenient Top-1, diff > 0 and p < 0.05.
- **Pass**: publish `jv7_m8_d384_s1-c40` as `vimeml-ja-v7-20m` in `Voltline/vimeml-ja-v7` (`20m/`) to unify mobile Japanese and Chinese onto `kvbatch-v5` / `VML2`. Otherwise mobile stays on `vimeml-ja-v6-20m`.

## Execution

Single GPU, sequential, in the checkout holding `outputs/benchmarks/ja-gen-confirmation/run-01`:

1. Verify committed unmodified files and registered SHA256 digests.
2. **Preflight** (development only): reproduce Wave 1 judged counts (kana `534 / 447`, colloquial `539 / 457`) within `±3` items and `0` fallbacks before opening test.
3. Write `outputs/benchmarks/ja-v7-20m-confirmation/consumption.json`, run both test splits once, and write `summary.json`.

Reports publish only aggregate numbers and item ids, never test texts or candidates.

## Limitations

- Third use of both test splits; drafted after prior v6 results and candidate development / device metrics were seen.
- Preflight compares aggregate hit counts (`±3`) rather than per-item development trajectories.
- Colloquial readings are automatic (LLM-confirmed, not human-reviewed).
