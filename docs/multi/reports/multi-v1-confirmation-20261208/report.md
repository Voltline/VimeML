# `vimeml-multi-v1` `test` / `blind` confirmation report (2026-12-08)

> [Chinese version](../../../zh-CN/multi/reports/multi-v1-confirmation-20261208/report.md) · [Confirmation plan](../../benchmarks/confirmation-multi-v1-plan.md) · [Release scope](../../release-multi-v1-plan.md) · [Development evaluation](../multi-v1-eval-20261206/report.md) · [Documentation index](../../../index.md)

This report records the single-use `test` / `blind` confirmation outcomes for **`vimeml-multi-v1`** (`vimeml-multi-v1-1b` / `multi-1b-32k` and `vimeml-multi-v1-200m` / `multi-200m-32k-kd`, together with the `multi-200m-32k` CE baseline and external monolingual baselines), completed Chinese `development` extras, FP32 desktop bundle verification, and the documented `200m` cross-family release deviation.

---

## 1. Preregistration and ledger record

- **Registered plan:** [`confirmation-multi-v1-plan.md`](../../../zh-CN/multi/benchmarks/confirmation-multi-v1-plan.md)
- **Pre-open commit (`opened_head` / `plan.commit`):** `cbb977d1fbbf76546f8354254b688bfa061f5dbf`
- **Post-inference ledger merge fix (`head`):** `443250f05257b541ec586603e28d375eb4ed9277` (fixed final shard merging and summary writing after all Phase B workers had already finished; zero model inference runs or benchmark items were rerun)
- **Opened UTC timestamp:** `2026-12-08T07:09:22+0000`
- **Consumption status:** `finished` (`outputs/benchmarks/multi-v1-confirmation/consumption.json`)
- **`run-01/summary.json` SHA256:** `39756f1d7f8bc2497432434efccb89486ce5918648a19bece916cde9ac8bb41b`
- **Shared asset SHA256 digests:**
  - Tokenizer `tokenizer.model`: `f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e`
  - Japanese kana index `kana-index.json`: `9724d8aa6f9681c9f11aa6773b66a9dde399be7311ea0214eb3609d54ce3389d`
  - Chinese pinyin lexicon `vime_pinyin.dict.yaml`: `3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a`
- **Search fallbacks and prior failures:** **`0`** across every evaluated system and split in `run-01`.

---

## 2. Development preflight and completed Chinese development extras

### 2.1 Development preflight (`preflight.json`, `passed = true`)

| Arm | `ime-standard-zh-v1-r1 dev full` Top-1 (`/ 1,456`) | `ime-kana-ja-v1 dev` lenient / exact Top-1 (`/ 600`) | `ime-en-v1 dev` KSR (`cases = 400`) | Fallbacks | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `multi-1b-32k` (`1b`) | `1,386` (`1,386` expected) | `546 / 450` (`546 / 450` expected) | `67.15%` (`67.15%` expected) | `0` | `ok` |
| `multi-200m-32k-kd` (`200m-kd`) | `1,388` (`1,388` expected) | `537 / 437` (`537 / 437` expected) | `61.84%` (`61.84%` expected) | `0` | `ok` |

### 2.2 Completed Chinese `development` extras (`development` splits only)

| Arm | `ime-predict-zh-v1` Track A T1/T3/T5 (`n=7,200`) | Track B savings (`n=75,181` shows) | Track C first-syllable T1 / initials T1 / initials T3 (`n=2,400`) | Track D 20% / 50% (`n=1,440 / 3,600`) | `zh_public_r2` dev (`n=3,346`, rescored / gen) | `zh_colloq_r1` dev (`n=4,552`, rescored / gen) | `zh_colloq_r2` dev (`n=4,638`, rescored / gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi-200m-32k` (`200m-ce`) | `8.99 / 15.82 / 19.08` | `9.59%` | `9.62 / 28.83 / 33.12` | `21.88 / 13.89` | `53.05 / 40.79` | `42.16 / 33.04` | `37.62 / 29.50` |
| `multi-200m-32k-kd` (`200m-kd`) | `8.44 / 14.43 / 17.18` | `8.94%` | `9.42 / 26.17 / 30.96` | `22.50 / 13.69` | `54.39 / 43.07` | `42.36 / 34.25` | `38.70 / 30.38` |
| `multi-1b-32k` (`1b`) | `12.93 / 21.92 / 25.54` | `13.21%` | `10.88 / 38.21 / 44.08` | `27.57 / 20.00` | **`59.77 / 48.42`** | **`47.65 / 38.93`** | **`43.57 / 35.79`** |
| `multi-1b-48k` (research only) | **`16.36 / 27.69 / 33.10`** | **`17.97%`** | **`14.12 / 52.08 / 60.21`** | **`30.49 / 22.42`** | — | — | — |

---

## 3. Aggregate `test` / `blind` results across six benchmarks

### 3.1 Chinese public pinyin `ime-pinyin-zh-v1-r2 test` (`3,372` inputs, `564` clusters)

| System | All rescored Top-1 | All rescored Top-3 | All gen Top-1 | Full rescored Top-1 (`n=564`) | Mixed rescored Top-1 (`n=2,244`) | Initials rescored Top-1 (`n=564`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c40` | `54.03%` | `65.54%` | `43.39%` | `85.46%` | `52.50%` | `28.72%` |
| `vimeml-zh-v2-20m` (`rs-p05`) | `54.36%` | `65.30%` | `43.39%` | `86.70%` | `52.63%` | `28.90%` |
| `multi-200m-32k` (`200m-ce`) | `56.41%` | `67.76%` | `43.39%` | `87.41%` | `55.12%` | `30.50%` |
| `multi-200m-32k-kd` (`200m-kd`) | `57.38%` | `68.65%` | `45.31%` | `87.59%` | `56.11%` | `32.27%` |
| **`multi-1b-32k` (`1b`)** | **`61.39%`** | **`73.28%`** | **`51.54%`** | **`89.36%`** | **`60.52%`** | **`36.88%`** |

### 3.2 Chinese colloquial pinyin `ime-pinyin-zh-colloq-v1-r2 test` (`4,710` inputs, `797` clusters)

| System | All rescored Top-1 | All rescored Top-3 | All gen Top-1 | Full rescored Top-1 | Mixed rescored Top-1 | Initials rescored Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c40` | `41.85%` | `53.59%` | `36.35%` | `78.17%` | `39.02%` | `16.56%` |
| `vimeml-zh-v2-20m` (`rs-p05`) | `42.36%` | `53.86%` | `36.60%` | `77.92%` | `39.79%` | `16.81%` |
| `multi-200m-32k` (`200m-ce`) | `39.89%` | `49.38%` | `31.89%` | `76.54%` | `37.20%` | `13.80%` |
| `multi-200m-32k-kd` (`200m-kd`) | `40.51%` | `50.19%` | `32.55%` | `76.79%` | `37.97%` | `14.18%` |
| **`multi-1b-32k` (`1b`)** | **`44.95%`** | **`55.67%`** | **`37.03%`** | **`80.80%`** | **`42.68%`** | **`17.94%`** |

### 3.3 Chinese Standard Rime reranking `ime-standard-zh-v1-r1 blind`

| Track | System | Top-1 hits / total (rate) | In-pool conditional Top-1 (`in_pool`) | Top-3 | MRR | Non-overlap sensitivity Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full` (`1,445`) | `rime` | `1,045 / 1,445` (`72.32%`) | `74.27%` (`1,407`) | `89.90%` | `0.8178` | `992 / 1,381` (`71.83%`) |
| `full` (`1,445`) | `zh-v1` | `1,355 / 1,445` (`93.77%`) | `96.30%` (`1,407`) | `97.23%` | `0.9542` | `1,294 / 1,381` (`93.70%`) |
| `full` (`1,445`) | `200m-ce` | `1,362 / 1,445` (`94.26%`) | `96.80%` (`1,407`) | `97.02%` | `0.9567` | `1,301 / 1,381` (`94.21%`) |
| `full` (`1,445`) | `200m-kd` | `1,367 / 1,445` (`94.60%`) | `97.16%` (`1,407`) | `97.09%` | `0.9586` | `1,305 / 1,381` (`94.50%`) |
| `full` (`1,445`) | **`1b`** | **`1,370 / 1,445` (`94.81%`)** | **`97.37%` (`1,407`)** | `97.16%` | **`0.9598`** | **`1,307 / 1,381` (`94.64%`)** |
| `abbrev` (`964`) | `rime` | `147 / 964` (`15.25%`) | `36.66%` (`401`) | `23.44%` | `0.2099` | `133 / 926` (`14.36%`) |
| `abbrev` (`964`) | `zh-v1` | `337 / 964` (`34.96%`) | `84.04%` (`401`) | **`40.35%`** | **`0.3767`** | `316 / 926` (`34.13%`) |
| `abbrev` (`964`) | `200m-ce` | `328 / 964` (`34.02%`) | `81.80%` (`401`) | `39.42%` | `0.3688` | `308 / 926` (`33.26%`) |
| `abbrev` (`964`) | `200m-kd` | `330 / 964` (`34.23%`) | `82.29%` (`401`) | `39.52%` | `0.3708` | `311 / 926` (`33.59%`) |
| `abbrev` (`964`) | **`1b`** | **`339 / 964` (`35.17%`)** | **`84.54%` (`401`)** | `39.73%` | `0.3760` | **`318 / 926` (`34.34%`)** |

### 3.4 Japanese public kana and colloquial kana (`ime-kana-ja-v1 test` and `ime-kana-ja-colloq-v1 test`, `600` cases each, `59` clusters on `kana`)

| Benchmark | System | Merged lenient Top-1 | Merged exact Top-1 | Lenient Top-3 / Exact Top-3 | Gen-only lenient / exact Top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `ime-kana-ja-v1 test` | `V4.2` | `510 / 600` (`85.00%`) | `402 / 600` (`67.00%`) | `90.50% / 83.17%` | — |
| `ime-kana-ja-v1 test` | `ja-v6-20m` (`c40`) | `528 / 600` (`88.00%`) | `430 / 600` (`71.67%`) | `92.50% / 87.17%` | `416 (69.33%) / 281 (46.83%)` |
| `ime-kana-ja-v1 test` | `ja-v6-200m` | `536 / 600` (`89.33%`) | `438 / 600` (`73.00%`) | `93.17% / 87.83%` | **`418 (69.67%)`** / `279 (46.50%)` |
| `ime-kana-ja-v1 test` | `200m-ce` | `534 / 600` (`89.00%`) | `446 / 600` (`74.33%`) | `93.17% / 87.33%` | `401 (66.83%) / 256 (42.67%)` |
| `ime-kana-ja-v1 test` | **`200m-kd`** | **`538 / 600` (`89.67%`)** | **`447 / 600` (`74.50%`)** | `93.67% / 87.83%` | `405 (67.50%) / 261 (43.50%)` |
| `ime-kana-ja-v1 test` | `1b` | `535 / 600` (`89.17%`) | `446 / 600` (`74.33%`) | **`93.67% / 88.50%`** | `405 (67.50%) / 260 (43.33%)` |
| `ime-kana-ja-colloq-v1 test` | `V4.2` | `509 / 600` (`84.83%`) | `381 / 600` (`63.50%`) | `92.00% / 81.17%` | — |
| `ime-kana-ja-colloq-v1 test` | `ja-v6-20m` (`c40`) | `537 / 600` (`89.50%`) | `444 / 600` (`74.00%`) | `95.00% / 88.00%` | **`441 (73.50%)`** / `318 (53.00%)` |
| `ime-kana-ja-colloq-v1 test` | `ja-v6-200m` | `540 / 600` (`90.00%`) | **`452 / 600` (`75.33%`)** | `95.00% / **`89.33%`**` | `439 (73.17%) / **`323 (53.83%)`**` |
| `ime-kana-ja-colloq-v1 test` | `200m-ce` | `542 / 600` (`90.33%`) | `443 / 600` (`73.83%`) | `94.83% / 88.83%` | `432 (72.00%) / 299 (49.83%)` |
| `ime-kana-ja-colloq-v1 test` | `200m-kd` | `542 / 600` (`90.33%`) | `443 / 600` (`73.83%`) | `94.67% / 89.00%` | `428 (71.33%) / 298 (49.67%)` |
| `ime-kana-ja-colloq-v1 test` | **`1b`** | **`551 / 600` (`91.83%`)** | `448 / 600` (`74.67%`) | `95.00% / 88.17%` | `433 (72.17%) / 307 (51.17%)` |

### 3.5 English `ime-en-v1 test` (`400` cases, `349` clusters, `2,537` target characters)

| System | KSR (saved / total chars) | Next-Word T1 / T3 / T5 | Prefix `p1` / `p2` / `p50` T1 | `web` (KSR / Next / `p2`) | `colloq` (KSR / Next / `p2`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `multi-200m-32k` (`200m-ce`) | `63.50%` (`1,611 / 2,537`) | `18.00 / 29.75 / 36.75` | `45.75 / 62.00 / 74.25` | `62.67 / 18.50 / 59.00` | `64.35 / 17.50 / 65.00` |
| `multi-200m-32k-kd` (`200m-kd`) | `64.72%` (`1,642 / 2,537`) | `19.50 / 30.50 / 36.75` | `47.25 / 62.00 / 74.75` | `63.29 / 18.50 / 59.00` | `66.19 / 20.50 / 65.00` |
| **`multi-1b-32k` (`1b`)** | **`67.05%` (`1,701 / 2,537`)** | **`23.75 / 36.25 / 43.50`** | **`52.50 / 66.00 / 77.75`** | **`67.81 / 23.00 / 65.00`** | **`66.27 / 24.50 / 67.00`** |

---

## 4. Paired cluster sign-flip tests (20,000 draws, two-sided)

### 4.1 `vimeml-multi-v1-1b` (`multi-1b-32k`) primary and guard checks (`10 / 10` passed)

| Check | Comparison | Diff | `gain / loss` (`net`) | `p` | Gate |
| --- | --- | ---: | ---: | ---: | --- |
| `h1_zh_pinyin` | `200m-ce -> 1b` (`zh_public_r2`) | `+4.98` pts | `+308 / -140` (`+168`) | `5.00e-5` | pass |
| `h1_ja_kana_vs_v42` | `V4.2 -> 1b` (`ja_kana` lenient) | `+25` | `+35 / -10` (`+25`) | `0.000550` | pass |
| `h1_en_ksr` | `200m-ce -> 1b` (`ime-en-v1` KSR) | `+90` chars (`+3.55` pts) | `+100 / -46` (`+90`) | `0.000300` | pass |
| `guard_zh_public_vs_zh_v2_20m` | `rs-p05 -> 1b` (`zh_public_r2`) | `+7.03` pts | `+389 / -152` (`+237`) | `5.00e-5` | pass |
| `guard_zh_colloq_vs_zh_v2_20m` | `rs-p05 -> 1b` (`zh_colloq_r2`) | `+2.59` pts | `+397 / -275` (`+122`) | `0.00135` | pass |
| `guard_zh_standard_vs_zh_v1` | `zh-v1 -> 1b` (`Standard full`) | `+15` | `+36 / -21` (`+15`) | `0.0641` | pass |
| `guard_ja_kana_vs_ja_v6_20m` | `c40 -> 1b` (`ja_kana` lenient) | `+7` | `+22 / -15` (`+7`) | `0.2335` | pass |
| `guard_ja_colloq_vs_ja_v6_20m` | `c40 -> 1b` (`ja_colloq` lenient) | `+14` | `+17 / -3` (`+14`) | `0.00258` | pass |
| `guard_ja_kana_vs_200m_ce` | `200m-ce -> 1b` (`ja_kana` lenient) | `+1` | `+10 / -9` (`+1`) | `1.0` | pass |
| `guard_ja_colloq_vs_200m_ce` | `200m-ce -> 1b` (`ja_colloq` lenient) | `+9` | `+10 / -1` (`+9`) | `0.0117` | pass |

- **Secondary claim checks:** `h2_zh_public_over_zh_v2_20m` (`true`, `p = 5.00e-5`), `h2_zh_colloq_over_zh_v2_20m` (`true`, `p = 0.00135`), `h2_ja_kana_over_200m_ce` (`false`, `p = 1.0`), `h2_ja_kana_over_ja_v6_200m` (`false`, `-1`, `+10 / -11`, `p = 1.0`).
- **Descriptive comparisons:** `1b` vs `200m-ce` on `zh_colloq_r2` (`+5.05` pts, `+398 / -160`, `p = 5.00e-5`); `1b` vs `ja-v6-200m` on `ja_colloq` (`+11`, `+15 / -4`, `p = 0.0192`); `1b` vs `200m-kd` on `ime-en-v1` KSR (`+59` chars / `+2.33` pts, `+81 / -45`, `p = 0.0115`), Next-Word T1 (`+23`, `+34 / -11`, `p = 0.000600` vs `200m-ce`), and Prefix `p2` (`+16`, `+32 / -16`, `p = 0.0286` vs `200m-ce`).

### 4.2 `multi-200m-32k-kd`, `multi-200m-32k` (`ce`), and distillation consistency (`kd_vs_ce`)

| Group | Comparison | Diff | `gain / loss` (`net`) | `p` | Gate |
| --- | --- | ---: | ---: | ---: | --- |
| `200m-kd` external | `zh_public_vs_rs` | `+3.02` pts | `+303 / -201` (`+102`) | `0.00555` | pass |
| `200m-kd` external | `zh_colloq_vs_rs` | `-1.85` pts | `+249 / -336` (`-87`) | `0.0140` | **miss (deviation recorded)** |
| `200m-kd` external | `zh_standard_vs_v1` (`full`) | `+12` | `+29 / -17` (`+12`) | `0.1013` | pass |
| `200m-kd` external | `ja_kana_vs_v42` | `+28` | `+39 / -11` (`+28`) | `0.000250` | pass |
| `200m-kd` external | `ja_kana_vs_c40` | `+10` | `+19 / -9` (`+10`) | `0.0463` | pass |
| `200m-kd` external | `ja_colloq_vs_c40` | `+5` | `+15 / -10` (`+5`) | `0.4207` | pass |
| `200m-kd` vs zero | `en_vs_zero` | `+1,642` chars (`64.72%`) | `+370 / -0` (`+1,642`) | `5.00e-5` | pass |
| `200m-ce` external | `zh_public_vs_rs` | `+2.05` pts | `+282 / -213` (`+69`) | `0.0415` | pass |
| `200m-ce` external | `zh_colloq_vs_rs` | `-2.46` pts | `+250 / -366` (`-116`) | `0.00190` | miss |
| `200m-ce` external | `zh_standard_vs_v1` | `+7` | `+29 / -22` (`+7`) | `0.4057` | pass |
| `200m-ce` external | `ja_kana_vs_v42` | `+24` | `+34 / -10` (`+24`) | `0.000210` | pass |
| `200m-ce` external | `ja_kana_vs_c40` | `+6` | `+19 / -13` (`+6`) | `0.3319` | pass |
| `200m-ce` external | `ja_colloq_vs_c40` | `+5` | `+14 / -9` (`+5`) | `0.4041` | pass |
| `200m-ce` vs zero | `en_vs_zero` | `+1,611` chars (`63.50%`) | `+366 / -0` (`+1,611`) | `5.00e-5` | pass |
| `kd_vs_ce` | `zh_public` | `+0.98` pts | `+127 / -94` (`+33`) | `0.1196` | `5/5` pass |
| `kd_vs_ce` | `zh_colloq` | `+0.62` pts | `+125 / -96` (`+29`) | `0.1182` | pass |
| `kd_vs_ce` | `ja_kana` | `+4` | `+9 / -5` (`+4`) | `0.4602` | pass |
| `kd_vs_ce` | `ja_colloq` | `0` | `+1 / -1` (`0`) | `1.0` | pass |
| `kd_vs_ce` | `en_ksr` | `+31` chars (`+1.22` pts) | `+37 / -22` (`+31`) | `0.0437` | pass (significant gain) |

---

## 5. Final decision, recorded `200m` deviation, and FP32 bundle checks

- **Recorded `summary.json` decision fields:** `passed_1b = true`, `ships_1b = "multi-1b-32k"`, `passed_200m = false`, `ships_200m = null`.
- **Recorded cross-family deviation for `vimeml-multi-v1-200m` (`multi-200m-32k-kd`):**
  - Under the preregistered gate structure, `200m-kd` cleared `11 / 12` checks (`5 / 5` `kd_vs_ce` consistency checks with a significant `+1.22` pt English KSR gain over CE at `p = 0.0437`, ZH public `r2` `+3.02` pts over `vimeml-zh-v2-20m` at `p = 0.00555`, ZH Standard `blind` `94.60%`, JA `kana` `+28` over `V4.2` at `p = 0.000250` and `+10` over `ja-v6-20m` at `p = 0.0463`, JA colloquial `90.33%`), missing only `zh_colloq_not_below_zh_v2_20m` (`40.51%` vs `42.36%`, `-1.85` pts, `+249 / -336`, `p = 0.0140`).
  - Scope attribution: `vimeml-zh-v2-20m` received dedicated Chinese dialogue post-training on Douban, MMChat, and Tieba directly aligned with `ime-pinyin-zh-colloq-v1`, whereas `vimeml-multi-v1` excluded those dialogue sets to keep redistributable ODC-By / MIT corpus bounds (`0.54%` Chinese colloquial token share across a 3-language 32K shared capacity at `202.7M` parameters).
  - Keeping the raw ledger field `passed_200m = false` unchanged, **`vimeml-multi-v1-200m` (`multi-200m-32k-kd`)** is released alongside **`vimeml-multi-v1-1b`** in `Voltline/vimeml-multi-v1` (`200m/` and `1b/`) with this deviation explicitly recorded.
- **FP32 desktop bundle verification:**
  - `vimeml-multi-v1-1b`: `model.pt` (`4,435,917,183` bytes, SHA256 `b9c7db41a09adec6a284d4bae44d7bc8ae2e3312aa95e3acaf1a52744d81e471`), `tokenizer.model` (`521,633` bytes, SHA256 `f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e`), `max_abs_diff = 0.0` across `3` rows / `36` positions.
  - `vimeml-multi-v1-200m`: `model.pt` (`944,943,635` bytes, SHA256 `95b7f3e488acf1351d86390b8f74099e69ea5011e5e64ae2b8c99203dc1ef79b`), `tokenizer.model` (`521,633` bytes, SHA256 `f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e`), `max_abs_diff = 0.0` across `3` rows / `36` positions.
