# `vimeml-ja-v7-20m` test confirmation report

> [Chinese version](../../../zh-CN/ja/reports/ja-v7-20m-confirmation-20270101/report.md)

Executed once on 2027-01-01 (`run-01`) under the [preregistered plan](../../benchmarks/confirmation-ja-v7-20m-plan.md) (commit `f8d27198b45319fab22246ac8826af64bd030947`). All values are aggregate statistics; no test texts or candidates are disclosed.

## Decision

```json
{
  "h1": true,
  "kana_lenient_not_below_c40": true,
  "colloq_lenient_not_below_c40": true,
  "h2": false,
  "passed": true,
  "mobile": "vimeml-ja-v7-20m"
}
```

- **Outcome**: `H1` passed and both `vimeml-ja-v6-20m` (`colloq-c40`) guards passed; `H2` did not reach significance (no claim that `v7-20m` exceeds `v6-20m` in accuracy). **`passed = true`**: `jv7_m8_d384_s1-c40` (`16,326,016` params, 8L `d=384` `Q=6/KV=1` pure fused MQA, 0 `ShortConv`) is cleared to release as `vimeml-ja-v7-20m` in `Voltline/vimeml-ja-v7` (`20m/`), replacing mobile `vimeml-ja-v6-20m` and unifying mobile inference on `kvbatch-v5` / `VML2` with `vimeml-zh-v3-20m`. Desktop `200M` remains in `Voltline/vimeml-ja-v6`.
- **Search fallbacks**: `kana = 0`, `colloq = 0`.
- **Elapsed time**: `552` s (`9m12s`).

## Development preflight (passed before opening test)

| Split | Items | Lenient Top-1 (judged / actual) | Exact Top-1 (judged / actual) | Fallbacks | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `ime-kana-ja-v1` development | 600 | `534 / 534` | `447 / 447` | 0 | Pass |
| `ime-kana-ja-colloq-v1` development | 600 | `539 / 539` | `457 / 457` | 0 | Pass |

Baseline rows are reused verbatim from `outputs/benchmarks/ja-gen-confirmation/run-01` (`summary.json` SHA256 `b7e098bf…fb044`); V4.2 and `c40` were not rerun.

## Preregistered hypotheses and guards (third opening of both test splits)

Two-sided `α = 0.05`; 59 author/dialogue clusters on `kana`, item-level pairing on `colloq`.

| Check | Split / metric | Baseline → candidate | Net (`+/−`) | Cluster sign-flip `p` | Exact McNemar `p` | 95% cluster CI | Gate |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **H1** | kana / lenient Top-1 | V4.2 → `jv7` | `+16` (`+31/−15`) | `0.0231` | `0.0259` | `[4, 29]` | Pass |
| **Guard 1** | kana / lenient Top-1 | `c40` → `jv7` | `−2` (`+8/−10`) | `0.7949` | `0.8145` | `[−9, 5]` | Pass |
| **Guard 2** | colloq / lenient Top-1 | `c40` → `jv7` | `+1` (`+10/−9`) | `1.0000` | `1.0000` | `[−7, 10]` | Pass |
| **H2** (claim only) | kana / lenient Top-1 | `c40` → `jv7` | `−2` (`+8/−10`) | `0.7949` | `0.8145` | `[−9, 5]` | Not met |

## Overall Top-1 / Top-3 hit rates (600 items each)

| Test split | Model | Lenient Top-1 | Lenient Top-3 | Exact Top-1 | Exact Top-3 | Gen-only lenient Top-1 | Gen-only exact Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ime-kana-ja-v1` test | V4.2 rerank | `510 (85.00%)` | `543 (90.50%)` | `402 (67.00%)` | `499 (83.17%)` | — | — |
| `ime-kana-ja-v1` test | `vimeml-ja-v6-20m` (`c40`) | `528 (88.00%)` | `555 (92.50%)` | `430 (71.67%)` | `523 (87.17%)` | `416 (69.33%)` | `281 (46.83%)` |
| `ime-kana-ja-v1` test | **`vimeml-ja-v7-20m` (`jv7`)** | **`526 (87.67%)`** | **`561 (93.50%)`** | **`439 (73.17%)`** | **`526 (87.67%)`** | **`425 (70.83%)`** | `278 (46.33%)` |
| `ime-kana-ja-colloq-v1` test | V4.2 rerank | `509 (84.83%)` | `552 (92.00%)` | `381 (63.50%)` | `487 (81.17%)` | — | — |
| `ime-kana-ja-colloq-v1` test | `vimeml-ja-v6-20m` (`c40`) | `537 (89.50%)` | `570 (95.00%)` | `444 (74.00%)` | `528 (88.00%)` | `441 (73.50%)` | `318 (53.00%)` |
| `ime-kana-ja-colloq-v1` test | **`vimeml-ja-v7-20m` (`jv7`)** | **`538 (89.67%)`** | **`570 (95.00%)`** | **`437 (72.83%)`** | **`529 (88.17%)`** | **`439 (73.17%)`** | `318 (53.00%)` |

## Descriptive paired tests (non-gating)

| Comparison | Net (`+/−`) | Cluster sign-flip `p` | Exact McNemar `p` | 95% CI |
| --- | ---: | ---: | ---: | --- |
| kana exact Top-1: V4.2 → `jv7` | `+37` (`+60/−23`) | `0.00065` | `5.97e-05` | `[18, 57]` |
| kana exact Top-1: `c40` → `jv7` | `+9` (`+22/−13`) | `0.0931` | `0.1755` | `[0, 18]` |
| colloq lenient Top-1: V4.2 → `jv7` | `+29` (`+42/−13`) | `0.00025` | `0.00011` | `[15, 44]` |
| colloq exact Top-1: V4.2 → `jv7` | `+56` (`+74/−18`) | `5.00e-05` | `3.10e-09` | `[38, 75]` |
| colloq exact Top-1: `c40` → `jv7` | `−7` (`+14/−21`) | `0.3088` | `0.3105` | `[−19, 5]` |

## Artifact digests

- Checkpoint `jv7_m8_d384_s1-c40/final.pt` SHA256: `d1f5b8c651c5b3395921b772e31c38e9015acf0437f10b1ed19c7805644bebd5`
- Inference bundle `manifest.json` SHA256: `96047a5a770037e14dcc1b2f69e57634fa469b3c9a39d59c23d481d1c62687c5`
- `summary.json` SHA256: `f49210d51bf267a3eebf939f890c939c041f21469a5e8386379abb8f92b2f0e0`
- `preflight.json` SHA256: `a5d652e919ca011027cf033ee4ed2d6dd29e3c59e640a65622e94de848fa8dac`
- `consumption.json` SHA256: `3564a632995ed14621811d22dbd9b9afe7dc90260ad0afa2d9f29fe52a9eda9a`

## Limitations

- Third opening of both test splits (after `v6-20m` and `v6-200m`), executed once.
- `H2` did not pass; no accuracy-superiority claim is made over `vimeml-ja-v6-20m`. The value of `vimeml-ja-v7-20m` is mobile efficiency (`rerank -14.0%`, `generateAndMerge -18.3%`, `ΔPeak -13.2 MiB / -27.1%`, 3×65s `100% <= 60 ms`; see the [Mac & device report](../../mac/mac-ja-v7-20m.md)) and runtime unification with Chinese `v3` on `kvbatch-v5` / `VML2`.
