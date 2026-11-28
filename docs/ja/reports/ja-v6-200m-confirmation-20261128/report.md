# vimeml-ja-v6-200m test confirmation

> [Chinese version](../../../zh-CN/ja/reports/ja-v6-200m-confirmation-20261128/report.md) (reference text)

2026-11-28. Run once (run-01) under the [vimeml-ja-v6-200m test confirmation plan](../../benchmarks/confirmation-ja-v6-200m-plan.md) (commit `e262e41`, registered before any 200M test result). This was the second use of the `ime-kana-ja-v1` and `ime-kana-ja-colloq-v1` test splits.

**Result: pass.** The 200M (`47721ddd…`) is used on the desktop as `vimeml-ja-v6-200m`.

- **H1**: kana test lenient Top-1, V4.2 reranking 510 (85.00%) → 200M 536 (89.33%), +26 (+39 / −13), cluster sign-flip p 0.00095. Passed.
- **Guards**: 200M against `vimeml-ja-v6-20m` (c40) in lenient Top-1: kana test +8 (p 0.15), colloquial test +3 (p 0.69); no drop. Met.
- **H2**: kana test lenient Top-1, c40 528 → 200M 536, +8 (+19 / −11), p 0.15. Not passed. Per the plan this does not change the release; the release notes say the desktop and phone models do not differ significantly on test.

## Run

- **Baselines**: V4.2 and c40 test results come from the 20M confirmation run-01 and were not rerun. The script checked its consumption record and `summary.json` (`b7e098bf…`), and that the four per-row files reproduce its tables:
  - V4.2 kana `d7b58c4b…`;
  - V4.2 colloquial `acd0207b…`;
  - c40 kana `4d64f1cd…`;
  - c40 colloquial `587e5f66…`.
- **Preflight** (development): the 200M regenerated kana and colloquial development with hit counts identical to the judged 2.2 results (kana 536 / 432, colloquial 538 / 451), no fallback.
- **Test**: the 200M ran both test splits with the 20M settings (constrained beam 16, top 10, merged with AzooKey N-best 20, λ = 1.6). 0 search fallbacks. One GPU, 332 s of script time.
- **Consumption record**: run-01 only, status finished, `summary.json` `8cfaa43b…`.
- **Verification**: every figure was recomputed from the per-row files (the 200M on both test splits and the four baseline files above) and matches `summary.json` exactly.

## Kana test (`ime-kana-ja-v1`, 600 items, 59 author / dialogue clusters)

| Setup | Lenient Top-1 | Lenient Top-3 | Exact Top-1 | Exact Top-3 | Generation-only lenient / exact Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.2 reranking | 510 (85.00) | 543 | 402 (67.00) | 499 | |
| `vimeml-ja-v6-20m` (c40) | 528 (88.00) | 555 | 430 (71.67) | 523 | 416 / 281 |
| **`vimeml-ja-v6-200m`** | **536 (89.33)** | **559** | **438 (73.00)** | **527** | 418 / 279 |

Lenient Top-1 by stratum (V4.2 / c40 / 200M):

| Stratum | Items | V4.2 | c40 | 200M |
| --- | ---: | ---: | ---: | ---: |
| 4–10 chars | 180 | 153 | 156 | 158 |
| 11–20 chars | 195 | 174 | 182 | 180 |
| 21–40 chars | 225 | 183 | 190 | 198 |
| with left context | 350 | 309 | 319 | 324 |
| without left context | 250 | 201 | 209 | 212 |
| WRIME | 400 | 318 | 335 | 342 |
| JMultiWOZ | 200 | 192 | 193 | 194 |
| D5 items | 19 | 16 | 17 | 17 |

## Colloquial test (`ime-kana-ja-colloq-v1`, 600 items, item-level pairing)

| Setup | Lenient Top-1 | Lenient Top-3 | Exact Top-1 | Exact Top-3 | Generation-only lenient / exact Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.2 reranking | 509 (84.83) | 552 | 381 (63.50) | 487 | |
| `vimeml-ja-v6-20m` (c40) | 537 (89.50) | 570 | 444 (74.00) | 528 | 441 / 318 |
| **`vimeml-ja-v6-200m`** | **540 (90.00)** | 570 | **452 (75.33)** | **536** | 439 / 323 |

Lenient Top-1 by rule band (V4.2 / c40 / 200M): zero (142 items) 111 / 126 / 129, low (136) 114 / 120 / 124, mid (148) 133 / 138 / 134, high (174) 151 / 153 / 153.

## Paired differences (items)

| Comparison | Set | Metric | Difference (+ / −) | p | Cluster bootstrap 95% |
| --- | --- | --- | ---: | ---: | --- |
| **H1**: V4.2 → 200M | kana | lenient Top-1 | **+26** (+39 / −13) | **0.00095** | [13, 41] |
| Guard / H2: c40 → 200M | kana | lenient Top-1 | +8 (+19 / −11) | 0.15 | [−1, 18] |
| Guard: c40 → 200M | colloquial | lenient Top-1 | +3 (+14 / −11) | 0.69 | [−7, 13] |
| V4.2 → 200M | kana | exact Top-1 | +36 (+69 / −33) | 0.0026 | [15, 58] |
| c40 → 200M | kana | exact Top-1 | +8 (+39 / −31) | 0.39 | [−9, 24] |
| V4.2 → 200M | colloquial | lenient / exact Top-1 | +31 (+44 / −13) / +71 (+88 / −17) | 0.0001 / < 0.0001 | |
| c40 → 200M | colloquial | exact Top-1 | +8 (+27 / −19) | 0.30 | [−5, 22] |

## Observations

- **Consistent with development**: on development the 200M was +25 over V4.2 and +7 over c40; on test +26 and +8.
- **The 200M's gain is in long sentences**: on the kana test it is 8 items above c40 at 21–40 characters and 7 above on WRIME; 2 below at 11–20 characters.
- **Exact Top-1**: the 200M was 8 below c40 on development and is 8 above on test, neither significant; the two models do not differ detectably in spelling.

## Release

- `vimeml-ja-v6-200m` is the desktop model; per the [release scope](../../release-ja-v6-plan.md) it still needs an FP32 desktop bundle and a Windows PyTorch desktop latency test.
- Both test splits have now been used twice; they are no longer unused sets and are not opened to confirm other checkpoints.
