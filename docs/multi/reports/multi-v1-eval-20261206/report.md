# `vimeml-multi-v1` training and unified `development` evaluation report (2026-12-06)

> [Chinese version](../../../zh-CN/multi/reports/multi-v1-eval-20261206/report.md) · [Training plan](../../training/training-multi-v1-plan.md) · [Documentation index](../../../index.md)

This report summarizes training completion, cross-vocabulary compression and perplexity benchmarks, and unified offline `development` IME results across all four **`vimeml-multi-v1`** runs: `multi-1b-32k`, `multi-200m-32k`, `multi-200m-32k-kd`, and `multi-1b-48k`.

> [!IMPORTANT]
> **Scope and research boundaries:**
> - **Offline `development` & `validation` only.** No held-out `test` or `blind` split (`ime-pinyin-zh-v1-r1 test`, `ime-standard-zh-v1-r1 blind`, `ime-kana-ja-v1 test`, `ime-kana-ja-colloq-v1 test`, `ime-en-v1 test`) was opened, read, or scored.
> - **Non-deployed research models.** No benchmark texts or examples are quoted. Local desktop/Apple latency and runtime packaging studies are deferred.

---

## 1. Training summary (`status = complete` for 4 / 4 runs)

All runs completed their planned schedules without optimizer divergence (`0` NaN steps). The three full-epoch pretraining arms finished in a single uninterrupted run; `multi-200m-32k-kd` resumed cleanly from `last.pt` during training with continuous validation curves.

| Model | Params | Vocab | Updates | Input Tokens | Pure Update Time | `final.pt` SHA256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `multi-1b-32k` | 1,041,855,232 | 32,768 | 318,382 / 318,382 | 163,351,100,297 | 166,256 s (46.18 h) | `0a5d2228e3ad4d6d…29d06f91e` |
| `multi-200m-32k` | 202,670,976 | 32,768 | 318,382 / 318,382 | 163,351,100,297 | 56,747 s (15.76 h) | `086d762bb1129b89…973db4870` |
| `multi-200m-32k-kd` | 202,670,976 | 32,768 | 40,000 / 40,000 | 20,522,884,314 | 15,823 s (4.40 h) | `ed0b9af1925c1386…79ecafedd` |
| `multi-1b-48k` | 1,075,409,664 | 49,152 | 300,387 / 300,387 | 154,257,919,895 | 170,039 s (47.23 h) | `3a8519673bcb37f3…9f74fbe22` |

### Selected FP32 training-checkpoint validation trajectories

`tf_exact` (exact sequence match under teacher forcing) is shown in parentheses for reading tasks (`seed`-matched `2,000` validation examples per store at training-eval steps):

- **`multi-1b-32k`:** monotonically improved across nearly all stores through step `318,382` (`zh_web 3.4656 -> 3.3544 -> 3.2377 -> 3.1622`; `ja_web 3.2437 -> 3.1631 -> 3.0848 -> 3.0294`; `en_web 3.1765 -> 3.0908 -> 3.0183 -> 2.9702`; `zh_pinyin tf_exact 0.4725 -> 0.5020 -> 0.5165 -> 0.5410`; `ja_kana tf_exact 0.7740 -> 0.7860 -> 0.7915 -> 0.8025` at `80K / 160K / 240K / 318,382`).
- **`multi-200m-32k`:** `zh_web 3.8131 -> 3.7295 -> 3.6534 -> 3.6035`; `ja_web 3.5467 -> 3.4766 -> 3.4089 -> 3.3623`; `en_web 3.3840 -> 3.3226 -> 3.2564 -> 3.2159`; `zh_pinyin tf_exact 0.3985 -> 0.4035 -> 0.4400 -> 0.4470`; `ja_kana tf_exact 0.7425 -> 0.7520 -> 0.7625 -> 0.7775`.
- **`multi-200m-32k-kd`:** initially rose slightly during LR warmup/head adjustment at step `10K` (`zh_web 3.6426 -> 3.6737`, `ja_web 3.3564 -> 3.3851`, `en_web 3.2179 -> 3.2408`), then dropped below the CE baseline across all `8 / 8` stores by step `30K–40K` (`zh_web 3.5974`, `ja_web 3.3192`, `en_web 3.1832`, `zh_pinyin 0.6511 / tf_exact 0.4545`, `ja_kana 0.0862 / tf_exact 0.7875`).
- **`multi-1b-48k`:** monotonically improved to step `300,387` (`zh_web 3.6453 -> 3.5151 -> 3.3916 -> 3.3415`; `ja_web 3.5255 -> 3.4362 -> 3.3525 -> 3.3189`; `en_web 3.2648 -> 3.1817 -> 3.0996 -> 3.0625`; `zh_pinyin tf_exact 0.4750 -> 0.5000 -> 0.5295 -> 0.5365`; `ja_kana tf_exact 0.7845 -> 0.7820 -> 0.7980 -> 0.8085`).

---

## 2. Vocabulary-invariant BPC / BPB and reading accuracy (`seed = 20261128`)

Measured after completion in unified `FP32` evaluation mode on the identical `2,000`-item-per-store anchor file `bpc-anchor-v1.jsonl` (`sha256` `7692d4919d2037c56da0e8b28a9bde9ad179579cb2975073bb7223f6be9410f1`, `0` truncations across all runs). Token-level `val_loss` cannot be compared directly across `32,768` vs `49,152` vocabularies; cross-vocabulary comparison relies on raw UTF-8 `BPC(incl EOS)`, `BPB(content)`, compression (`tok/char`), and reading `tf_exact`.

| Store (2,000 docs) | Metric | `multi-1b-32k` | `multi-200m-32k` | `multi-200m-32k-kd` | `multi-1b-48k` |
| --- | --- | ---: | ---: | ---: | ---: |
| `zh_web` (147,285 chars) | BPC(`incl EOS`) / BPB | 3.1831 / 1.1142 | 3.6179 / 1.2665 | 3.5732 / 1.2509 | **3.1774** / **1.1116** |
| `zh_web` | `val_loss` (`tok/char`) | 3.2038 (0.6747) | 3.6426 (0.6747) | 3.5974 (0.6747) | 3.3257 (0.6405) |
| `zh_colloq` (32,517 chars) | BPC(`incl EOS`) / BPB | **5.1555** / **1.7112** | 5.4731 / 1.8162 | 5.4350 / 1.8039 | 5.1996 / 1.7156 |
| `zh_colloq` | `val_loss` (`tok/char`) | 4.5345 (0.7266) | 4.8138 (0.7266) | 4.7803 (0.7266) | 4.7548 (0.6879) |
| `zh_pinyin` | `tf_exact` (`val_loss`) | 54.45% (0.4987) | 44.15% (0.6769) | 45.45% (0.6511) | **55.10%** (0.5250) |
| `ja_web` (97,245 chars) | BPC(`incl EOS`) / BPB | **2.5571** / **0.9010** | 2.8185 / 0.9936 | 2.7832 / 0.9813 | 2.5641 / 0.9024 |
| `ja_web` | `val_loss` (`tok/char`) | 3.0633 (0.5562) | 3.3564 (0.5562) | 3.3192 (0.5562) | 3.2456 (0.5194) |
| `ja_colloq` (63,864 chars) | BPC(`incl EOS`) / BPB | **3.0882** / 1.0484 | 3.2942 / 1.1190 | 3.2605 / 1.1074 | 3.0954 / **1.0482** |
| `ja_colloq` | `val_loss` (`tok/char`) | 3.7468 (0.5445) | 4.0139 (0.5445) | 3.9793 (0.5445) | 4.0355 (0.5072) |
| `ja_kana` | `tf_exact` (`val_loss`) | 81.40% (0.0699) | 78.30% (0.0928) | 78.75% (0.0862) | **82.40%** (0.0720) |
| `en_web` (399,274 chars) | BPC(`incl EOS`) / BPB | 1.0687 / 1.0542 | 1.1779 / 1.1623 | 1.1653 / 1.1499 | **1.0680** / **1.0526** |
| `en_web` | `val_loss` (`tok/char`) | 2.9231 (0.2464) | 3.2179 (0.2464) | 3.1832 (0.2464) | 3.0774 (0.2349) |
| `en_colloq` (350,093 chars) | BPC(`incl EOS`) / BPB | 1.1908 / 1.1780 | 1.2920 / 1.2785 | 1.2813 / 1.2679 | **1.1894** / **1.1763** |
| `en_colloq` | `val_loss` (`tok/char`) | 2.9679 (0.2722) | 3.2186 (0.2722) | 3.1910 (0.2722) | 3.0521 (0.2650) |

---

## 3. Unified trilingual `development` IME evaluations

All downstream evaluations ran in `FP32` under identical decoding protocols (`beam = 16`, top `10` generated hypotheses rescored with each model's own LM prior at `λ = 1.6`, `0` prior failures, and `0` search fallbacks across all `4` models).

### 3.1 Chinese: `ime-standard-zh-v1-r1` and `ime-pinyin-zh-v1-r1` (`development`)

- `ime-standard-zh-v1-r1` fixed Rime pool rerank: `full` (`1,456` items, `1,420` in pool) and `abbrev` (`990` items).
- `ime-pinyin-zh-v1-r1` generation + self-rescoring (`3,444` inputs: `578` full, `2,288` mixed abbreviation, `578` all-initials).

| Benchmark / Track | Metric | `multi-1b-32k` | `multi-200m-32k` | `multi-200m-32k-kd` | `multi-1b-48k` |
| --- | --- | ---: | ---: | ---: | ---: |
| `zh_standard/full` (1,456) | Top-1 (hits) / Top-3 / MRR | **95.19%** (1,386) / 97.32% / 0.9620 | 94.71% (1,379) / 97.25% / 0.9598 | **95.33%** (1,388) / 97.25% / 0.9629 | 95.12% (1,385) / 97.25% / 0.9615 |
| `zh_standard/abbrev` (990) | Top-1 (hits) / Top-3 / MRR | 34.55% (342) / 38.59% / 0.3687 | 33.94% (336) / 38.69% / 0.3651 | 34.55% (342) / 38.89% / 0.3689 | **34.65%** (343) / 38.48% / 0.3681 |
| `zh_pinyin/all` (3,444) | Gen Top-1 / Top-3 / Top-10 (`λ=0`) | **53.80% / 67.83% / 77.18%** | 46.95% / 61.82% / 71.52% | 48.84% / 62.98% / 72.47% | 52.47% / 67.57% / 76.95% |
| `zh_pinyin/all` (3,444) | Self-rescored Top-1 (`λ=1.6`) | **63.73%** | 58.22% | 60.19% | 62.78% |
| `zh_pinyin/full` (578) | Gen (`λ=0`) / Rescored (`λ=1.6`) | **87.37%** / **91.35%** | 81.83% / 88.24% | 82.70% / 88.75% | 87.02% / 90.66% |
| `zh_pinyin/mixed` (2,288) | Gen (`λ=0`) / Rescored (`λ=1.6`) | **51.31%** / **63.55%** | 44.41% / 57.43% | 46.11% / 59.48% | 49.26% / 61.80% |
| `zh_pinyin/initials` (578) | Gen (`λ=0`) / Rescored (`λ=1.6`) | 30.10% / 36.85% | 22.15% / 31.31% | 25.78% / 34.43% | **30.62%** / **38.75%** |

### 3.2 Japanese: `ime-kana-ja-v1`, `ime-kana-ja-colloq-v1`, and `Standard` (`development`)

Candidate lists merge frozen AzooKey `N-best 20` with constrained `beam = 16` top-10 generation using each tokenizer's kana index (`kana-index-v32768.json` SHA256 `9724d8aa…`, `kana-index-v49152.json` SHA256 `09f75cd6…`), scored by `gen_score + λ × lm_score` (`λ = 1.6`). Reference AzooKey order on `Standard` (`728` items): `453 / 728` (`62.23%`) exact Top-1 and `551 / 728` (`75.69%`) lenient Top-1.

| Benchmark | Metric | `multi-1b-32k` | `multi-200m-32k` | `multi-200m-32k-kd` | `multi-1b-48k` |
| --- | --- | ---: | ---: | ---: | ---: |
| `ja_kana` (600) | Merged lenient Top-1 / Top-3 (`λ=1.6`) | 91.00% (546) / 94.33% | 89.83% (539) / 93.33% | 89.50% (537) / 93.83% | **91.17%** (547) / 94.33% |
| `ja_kana` (600) | Merged exact Top-1 (`λ=1.6`) | 75.00% (450) | 73.33% (440) | 72.83% (437) | **75.17%** (451) |
| `ja_kana` (600) | LM-only rerank lenient / exact | 87.50% / **70.83%** | 87.50% / 70.33% | 87.33% / 69.83% | 87.50% / 70.17% |
| `ja_kana` (600) | Gen-only lenient / exact (`best λ`) | 67.83% / 44.67% (`1.2: 91.00%`) | 68.17% / 44.17% (`1.6: 89.83%`) | 68.83% / 44.17% (`2.5: 89.83%`) | **71.67%** / **50.17%** (`1.6: 91.17%`) |
| `ja_colloq` (600) | Merged lenient Top-1 / Top-3 (`λ=1.6`) | **91.50%** (549) / 95.50% | 89.67% (538) / 95.00% | 89.50% (537) / 94.67% | 90.83% (545) / **96.17%** |
| `ja_colloq` (600) | Merged exact Top-1 (`λ=1.6`) | 76.00% (456) | 75.33% (452) | 75.50% (453) | **76.67%** (460) |
| `ja_colloq` (600) | LM-only rerank lenient / exact | **88.33%** / 68.83% | 87.00% / 65.83% | 86.67% / 66.33% | 87.17% / **69.00%** |
| `ja_colloq` (600) | Gen-only lenient / exact (`best λ`) | 71.83% / 51.83% (`1.6: 91.50%`) | 70.17% / 51.50% (`0.8: 89.83%`) | 70.50% / 51.33% (`0.8: 89.50%`) | **76.50%** / **57.00%** (`0.8: 91.00%`) |
| `ja_standard` (728) | LM-only exact Top-1 / Top-3 / lenient Top-1 | 74.31% (541) / **84.62%** / **89.42%** (651) | 73.90% (538) / 84.20% / 88.46% (644) | 73.08% (532) / 83.79% / 87.77% (639) | **74.59%** (543) / **84.62%** / 88.74% (646) |

### 3.3 English (`ime-en-v1/development`) and descriptive `cs-probe-v1`

- `ime-en-v1/development` (`400` total: `200` web + `200` colloquial, `beam = 16`).
- `cs-probe-v1` (`300` `zh_en` + `300` `ja_en`, `beam = 4`; descriptive only).

| Benchmark / Track | Metric | `multi-1b-32k` | `multi-200m-32k` | `multi-200m-32k-kd` | `multi-1b-48k` |
| --- | --- | ---: | ---: | ---: | ---: |
| `ime-en-v1/overall` (400) | Next-word Top-1 / Top-3 / Top-5 | **21.75%** / 35.50% / 41.75% | 17.50% / 29.25% / 34.75% | 16.50% / 28.00% / 35.50% | 21.50% / **36.50%** / **42.50%** |
| `ime-en-v1/overall` (400) | Prefix `p1` / `p2` / `p50` Top-1 | 49.50% / 66.00% / 77.75% | 43.50% / 61.75% / 74.25% | 41.75% / 59.75% / 74.00% | **49.75%** / **66.25%** / **79.75%** |
| `ime-en-v1/overall` (400) | Keystroke savings (`KSR`) | 67.15% | 62.27% | 61.84% | **67.46%** |
| `ime-en-v1/web` (200) | Next T1 / `p2` T1 / `p50` T1 / KSR | **20.50%** / **64.00%** / **78.50%** / 66.47% | 17.00% / 59.50% / 74.50% / 61.65% | 15.50% / 58.50% / 75.00% / 61.50% | 19.00% / 63.50% / **78.50%** / **66.69%** |
| `ime-en-v1/colloq` (200) | Next T1 / `p2` T1 / `p50` T1 / KSR | 23.00% / 68.00% / 77.00% / 67.88% | 18.00% / 64.00% / 74.00% / 62.94% | 17.50% / 61.00% / 73.00% / 62.21% | **24.00%** / **69.00%** / **81.00%** / **68.29%** |
| `cs-probe/zh_en` (300) | BPC / `tf_exact` / `gen4` exact | **0.2341** / 34.33% / 39.67% | 0.3913 / 24.00% / 26.67% | 0.3719 / 25.00% / 28.00% | 0.2356 / **35.67%** / **42.67%** |
| `cs-probe/zh_en` (300) | ASCII anchor `CI%` / `CS%` (413) | 97.09% / 80.39% | 92.01% / 70.94% | 94.67% / 76.03% | **98.31%** / **81.84%** |
| `cs-probe/ja_en` (300) | BPC / `tf_exact` / `gen4` exact | **0.0729** / **59.67%** / **59.00%** | 0.1007 / 51.00% / 55.33% | 0.0944 / 49.67% / 53.00% | 0.0765 / 56.00% / 57.33% |
| `cs-probe/ja_en` (300) | ASCII anchor `CI%` / `CS%` (423) | **99.76%** / **79.20%** | 99.29% / 78.96% | 99.05% / 77.54% | 99.53% / 78.96% |

---

## 4. Key comparisons, observations, and limitations

1. **Capacity scaling at `32K` (`200M CE -> 1B`):** Scaling `~5.1×` parameters on identical `163.35B` input tokens consistently improves all 3 languages and code-switching: Chinese rescored pinyin Top-1 rises `+5.51` points (`58.22% -> 63.73%`), `zh_pinyin tf_exact` `+10.30` points (`44.15% -> 54.45%`), `ja_kana` merged lenient `+1.17` points (`89.83% -> 91.00%`), `ja_colloq` `+1.83` points (`89.67% -> 91.50%`), `ime-en-v1` next-word Top-1 `+4.25` points and `KSR` `+4.88` points (`62.27% -> 67.15%`), and `cs-probe/zh_en` `gen4` `+13.00` points (`26.67% -> 39.67%`).
2. **Online distillation (`200M CE -> 200M KD`) helps validation perplexity and Chinese, while Japanese and English small-set metrics drift slightly down:**
   - Across all `8 / 8` validation sets, KD improves loss and raw-text BPC monotonically by `-0.0066` to `-0.0451` nats (`10.3%–28.6%` of the `200M -> 1B` gap recovered), and improves both reading `tf_exact` metrics (`zh_pinyin +1.30 pt`, `ja_kana +0.45 pt`).
   - Chinese downstream benchmarks respond strongly: `zh_standard/full +0.62 pt` (`95.33%`, reaching the `1B` teacher's `95.19%`), `abbrev +0.61 pt` (`34.55%`), and `zh_pinyin` rescored Top-1 `+1.97 pt` (`58.22% -> 60.19%`, with `initials +3.11 pt`). `cs-probe/zh_en` also rises (`gen4 +1.33 pt`, `CS% +5.09 pt`).
   - By contrast, Japanese and English dev metrics edge slightly below `200M CE` (`ja_kana -0.33 pt` / `-2` items at `λ = 1.6`, though `best_λ = 2.5` ties `89.83%`; `ja_colloq -0.17 pt` / `-1` item; `ja_standard -6` items `73.90% -> 73.08%`; `ime-en-v1` `KSR -0.43 pt`, next-word `-1.00 pt` / `-4` items; `cs-probe/ja_en` `tf_exact -1.33 pt`). Note that these dev sets contain `400–728` items (where `1` item is `0.14–0.25` percentage points) and KD ran a single un-tuned `40K`-step schedule (`α = 0.5, lr = 1.5e-4`); diagnosing whether language-balanced KD temperatures, higher student capacity, or longer KD schedules close this divergence remains open.
3. **`1B 32K vs 48K` shows a trade-off between compression/standalone generation and Chinese `mixed` pinyin accuracy:**
   - **Sequence compression & standalone generation:** `48K` reduces tokens per character by `4.7%–6.6%` (`zh_web -5.1%`, `ja_web -6.6%`, `en_web -4.7%`) and lowers `web` BPC slightly on `zh_web` (`-0.0058`) and `en_web` (`-0.0006`–`-0.0015`). It also raises `val_bpc` reading `tf_exact` (`zh_pinyin +0.65 pt`, `ja_kana +1.00 pt`) and strongly lifts Japanese standalone `generation_only` Top-1 (`+3.84 pt` on `ja_kana`, `+4.67 pt` on `ja_colloq` lenient; `+5.50 pt` / `+5.17 pt` exact).
   - **Downstream split:** `48K` leads slightly on `ja_kana` merged (`+0.17 pt`), `ja_standard` (`+2` items), `ime-en-v1` `KSR` (`+0.31 pt`, `p50 +2.00 pt`), `zh_pinyin/initials` (`+1.90 pt`), and `cs-probe/zh_en` (`gen4 +3.00 pt`). However, `32K` remains ahead on `zh_pinyin/all` rescored (`63.73%` vs `62.78%`, `-0.96 pt`, driven by `mixed` `-1.75 pt` and `full` `-0.69 pt`), `ja_colloq` merged lenient (`-0.67 pt`), `zh_colloq` BPC (`+0.0441`), and `cs-probe/ja_en` (`tf_exact -3.67 pt`).
   - **Confounders and unmeasured constraints:** Two factors are not yet separated: (i) the fixed 1-epoch raw-document protocol gave `multi-1b-48k` `5.65%` fewer optimizer updates (`300,387` vs `318,382`), which may affect Chinese `mixed` subword composition and colloquial generalization; and (ii) a `49,152`-entry output head adds `~50%` projection work at every decoding step compared to `32,768`, and desktop decoding latency has not yet been benchmarked.
4. **Non-paired comparison against monolingual desktop development baselines (for orientation only):** Using previously reported development figures from [zh-800m arch2](../../../zh/reports/zh-800m-arch2-eval-20261123/report.md), [zh-200m](../../../zh/reports/zh-200m-pinyin-eval-20261116/report.md), and [ja-v6-200m](../../../ja/reports/ja-gen-stage2-200m-20261128/report.md) (trained with dedicated `12K` tokenizers and different token counts/corpus mixes, so not statistically paired):
   - Chinese: `multi-1b-32k` (`95.19%` `zh_standard/full`, `63.73%` `zh_pinyin` rescored) exceeds `zh-200m` (`95.2%` / `58.8%`) and narrows the gap to monolingual `zh-800m-arch2` (`94.99%` / `65.9%`), though `2.17` points remain behind `800M` on `zh_pinyin`.
   - Japanese: `multi-1b-32k` and `multi-1b-48k` outperform monolingual `ja-v6-200m` across all three Japanese development sets (`ja_kana` `91.00%–91.17%` vs `89.33%`; `ja_colloq` `91.50%–90.83%` vs `89.67%`; `ja_standard` `541–543` vs `517 / 728`), helped by `ja-gen-export-v2` doubling the FineWeb-2 shard pool and scaling to `1B`.

---

## 5. Execution record and deferred next steps

- **Offline artifacts verified:** Every model checkpoint was evaluated via its SHA256-pinned `final.pt`; `bpc-anchor-v1.jsonl` (`7692d491…`) and `cs-probe-v1` (`ca33d4a7…`) remained identical across `32K` and `48K` evaluations.
- **Next steps (currently paused):**
  1. Benchmark `32K` vs `48K` FP16/PyTorch desktop decoding latency once local latency work resumes.
  2. Decide vocabulary selection (`32,768` vs `49,152`) and inspect `200M KD` cross-lingual trade-offs before any confirmation plan or `test` set is registered or opened.
