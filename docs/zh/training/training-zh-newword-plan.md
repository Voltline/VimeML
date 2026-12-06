# New-word slot-replacement augmentation plan (`vimeml-zh-v2-20m`)

Drafted 2026-12-06 and committed before training (preregistered). The Chinese version, [docs/zh-CN/zh/training/training-zh-newword-plan.md](../../zh-CN/zh/training/training-zh-newword-plan.md), is the reference text.

This plan changes only the training data. Architecture, export and client stay as they are. The goal is that the 20M model ranks unseen new words (person, place and organization names, terms) by their context, instead of placing them below a homophonous common sentence because the character string is unfamiliar. Training and evaluation read development only.

## 1. Background

User lexicons were simulated on the colloquial development set with the local Vime replica ([scripts/zh/vime_sim](../../../scripts/zh/vime_sim/)). Its top-1 agreement with the phone is 98.8% for full pinyin and 95.2% for abbreviated input. All numbers come from simulator runs on 2026-12-06 with the deployed `colloq-c40`.

**Useful lexicon**: 137 target words, each one Rime does not put first when its spelling is typed alone.

| Full-pinyin Top-1 | Sentences with a lexicon word (134) | Other sentences (636) |
| --- | ---: | ---: |
| No lexicon | 53.7% | 77.4% |
| Imported into the Rime user dictionary (1 commit per word, as a cell dictionary) | 54.5% | 77.2% |

Importing the words does almost nothing. Rime does not bring them forward, and the model scores them low.

**Noise lexicon**: 882 homophone distractors. Importing them lowers full-pinyin Top-1 from 73.25% to 71.56%.

**Flat client-side bonus**: adding "lexicon-covered characters × b" to the model score gains and loses about equally.

| b | Useful lexicon, full Top-1 | Noise lexicon, full Top-1 |
| ---: | ---: | ---: |
| 2 | +0.9 | −1.4 |
| 3 | +1.6 | −4.3 |

A flat bonus cannot tell when a word belongs, so it is dropped and the client is not changed. The problem is on the model side. A new word is split into single characters or short subwords, and every step pays a "rare" cost. Even where the context fits, the sentence scores below a homophonous common sentence.

**Hypothesis**: if training replaces name and term slots with other words, unfamiliar combinations included, the model learns two things:

- an unfamiliar string in such a slot is normal, and the context decides;
- a new word mentioned earlier is likely to come up again.

The rare-string cost of a new word then falls, and common words keep their scores. The client's unified score is `gen + 1.6 × lm`, where lm is the same model's plain-text score, so plain-text samples are replaced as well.

## 2. Data

### 2.1 Slots

- **Tagging**: jieba part-of-speech tagging (version recorded in the manifest) marks four slot classes in each paragraph:
  - `PER`: person names, `nr`;
  - `LOC`: places, `ns`;
  - `ORG`: organizations, `nt`;
  - `TERM`: other proper nouns `nz`, plus common nouns `n` below training-corpus frequency `f_rare`.
- **Alignment**: both ends of a slot must fall on Rime segmentation boundaries (`ReadingTable.segment`), or the slot is skipped. The readings of the rest of the text then stay unchanged.
- **Length**: only slots of 2–6 characters are used.
- When a slot word occurs several times in a paragraph, every occurrence is replaced by the same new word, including those in the context. This is how the model learns that a new word mentioned earlier is reused later.

### 2.2 Replacement lexicon

Every word carries its readings and uses only characters of the 通用规范汉字表, so Vime can type it and generation can reach it.

- **`PER`, synthetic names**:
  - Surnames: common single and compound surnames, drawn by frequency. Polyphonic surnames take fixed readings (单 shan, 曾 zeng, 仇 qiu, 区 ou, 解 xie, 朴 piao, 查 zha, 盖 ge, ...).
  - Given names: 1–2 characters from the name characters counted in corpus `nr` tags. A polyphone is used only if its main reading's share is ≥ `common_reading_share`.
  - A small share of forms like 小X, 老X and X总.
- **`LOC` / `ORG` / `TERM`, corpus words**:
  - Slot words of the same class are collected from the training corpora and split by frequency into common (≥ `f_rare`) and rare.
  - Readings come from the Rime dictionary first. A word outside it takes each character's default reading, and a word with a polyphone below the share above is dropped.
- **Draw**: each replacement draws within its class, 70% rare and 30% common. The model mostly sees unfamiliar combinations without losing its judgment of common proper nouns.
- **Held out for evaluation**: 10% of the lexicon, by word hash, is reserved for evaluation and never used in training. Evaluation names are generated with a separate seed, and any name found in the training corpora is removed.

### 2.3 Samples

- `zh_pinyin_data` gets `mode = "slot"`, built like typo mode:
  - documents, splits and fractions match the corresponding stores;
  - seeds are `"<key>#slot"`;
  - existing stores are not touched.
- **Pinyin samples**:
  - when the output span of a paragraph holds a slot, it is replaced with `slot_probability`, at most two slots per sample, and a full, mixed or initials sample is drawn with the original kind weights;
  - no error samples;
  - `Pinyin.sample` accepts forced reading segments, so replacement readings bypass Rime segmentation.
- **Plain-text samples**: the whole paragraph gets the same replacement, then windows are cut as usual.
- **Sources**: the four stores of c40 at its proportions (the base pinyin store `zh-pinyin-v2-12k`, the r1 and r2 colloquial paragraphs, and the round-2 chat store), train splits only.
- **Distillation**: the store enters as one `[[data.extra]]` with `ce_only = true` and trains on cross-entropy alone. The 200M teacher has not seen the replacement words either, and its soft labels would pull scores back toward common words.
- **Manifest statistics** (counts only):
  - slots and replacements per class, and the rare share;
  - pinyin samples whose context holds the same new word;
  - skipped slots by reason: boundary mismatch, uncertain reading, length.
- **Unit tests**: with `mode = "slot"` off, existing stores must be byte-identical. Keys and output of forced reading segments must agree.

## 3. Arms

All arms continue from `colloq-c40` final:

- 10,000 updates per arm, 512 samples per update, with c40's per-kind totals;
- peak LR 5e-5 decaying to 1e-5, warmup 500;
- c40's teacher, α and temperature;
- seed `20261206`.

| Arm | Slot samples per update | Rest |
| --- | --- | --- |
| `nw-ctrl` | 0 | c40 mix |
| `nw-s10` | about 10% (52), `ce_only` | base and colloquial scaled down |
| `nw-s20` | about 20% (104), `ce_only` | as above |
| winner `-s2` | as the winner | seed `20261207` |

- `nw-ctrl` is c40 with 10,000 more updates and isolates the effect of training longer. Every comparison is made against `nw-ctrl`.
- `slot_probability` and `f_rare` are set from the store preview before the build and then frozen: at least 80% of slot samples carry a replacement.

## 4. Evaluation

Everything reads development only; test and blind are not read. Significance uses a paired sign-flip test over sentence clusters.

### 4.1 Primary: new-word set `ime-pinyin-zh-newword-v1`

- It is built from development sentences of the colloquial and public pinyin sets. Slots are tagged as in 2.1 and replaced with held-out words of the same class from 2.2.
- The record format is the public pinyin set's (`full_input` plus abbreviations), with forced readings.
- Two subsets:
  - **A, no context**: every sentence has at least one replaced slot;
  - **B, mentioned before**: the context is another development sentence of the same class whose slot holds the same new word. This tests whether a new word mentioned earlier is reused.
- The metric is the public pinyin set's: Vime search (beam 16 per key position), the top 10 rescored with the model's own scores (λ = 1.6), and the rescored Top-1. New-word hit (the replaced word exactly right in Top-1) is also reported.
- Before freezing, an overlap scan runs against all training corpora, as for the colloquial set. The manifest is committed before training starts.

### 4.2 Guards

Against `nw-ctrl`, none may drop significantly or by more than 0.5 pt:

1. **Original sentences**: Top-1 on the unreplaced versions of the new-word sentences. This tests whether the model starts picking rare homophones in name slots.
2. **Colloquial set**: development self-rescored Top-1.
3. **Public pinyin set**: development self-rescored Top-1.
4. **Noise lexicon end to end**: the local Vime replica on colloquial development with the noise lexicon of section 1 imported.

### 4.3 Secondary (descriptive only)

- Local Vime replica with the useful lexicon imported: Top-1 of sentences with a lexicon word, against the 53.7% / 54.5% of section 1;
- natural new-word subset: development sentences of the colloquial and public pinyin sets that hold a word with training-corpus frequency ≤ 2;
- prediction track A Top-3.

## 5. Decision

1. Of `nw-s10` and `nw-s20`, those whose new-word Top-1 (A and B together) is significantly above `nw-ctrl` and that pass every guard qualify, and the one higher on the primary metric is chosen. If neither qualifies, the plan ends and the result is recorded.
2. The winner's `-s2` must also be significantly above `nw-ctrl` and pass the guards, or the plan ends.
3. If so, it is confirmed through the usual v2-20m process:
   - a test confirmation on the r2 colloquial and public pinyin tests frozen in Loop20M-v2 Phase 0d, plus a test version of the new-word set built the same way from both r2 tests and frozen when the new-word set is built;
   - Mac Core ML alignment.
4. Deployment is a model-file swap, and export is unchanged. Whether it replaces the deployed `colloq-c40` is up to the client; this plan does not change Vime.
5. If slot augmentation gives nothing, the next step is a lexicon-hint task: lexicon candidates placed before the input, with distractors mixed in during training. That belongs to Loop20M-v2 Stage 2 and needs the client's cooperation.

## 6. Relation to Loop20M-v2

This plan does not depend on a new architecture and can run before or alongside Loop20M-v2 Phase 1 (Stage 3 on c40). If it passes, the slot store is reused as a Loop20M-v2 Stage 2 data source, and Stage 3 starts from this plan's winner.

## 7. Effort

| Step | Estimate |
| --- | --- |
| Slot tagging, replacement lexicon, `mode = "slot"`, forced readings, unit tests | about 2 days of code |
| New-word set builder and freeze | about half a day |
| Store build | a few hours |
| Training: 3 arms × 10,000 updates plus 1 seed arm | each about 1/3 of a colloquial arm (10,000 vs 30,000 updates) |
| Evaluation: benchmarks and local Vime replica | about half a day |

## 8. Risks

- **Tagging noise**: jieba tags some common words as proper nouns. Boundary alignment and the length limit filter some of these. The build preview is spot-checked per class, locally only; documents record counts only.
- **Over-acceptance**: the model may come to prefer rare homophones in name slots. Guards 1 and 4 test exactly this.
- **Synthetic vs real new words**: the natural new-word subset is the secondary reference.
- **Reading errors**: polyphones are filtered by share, and synthetic names hold no unfiltered polyphones.

## Not in this plan

- Client scoring, lexicon bonuses or any Vime code change;
- lexicon-hint tokens;
- Japanese.

## Deviations

### Implementation details fixed before training (2026-12-06, with the code)

These points were set with the code, before training, and are frozen from here on:

- **Four slot stores**: `zh_pinyin_data` reads one export per build, so each c40 source gets its own slot store (`data-zh-slot-{base,colloq-r1,colloq-r2,chat2}.toml`). Each enters as its own `ce_only` `[[data.extra]]` rather than as one combined store. Slot samples per update are split by c40's source shares:
  - `nw-s10`: 31 / 8 / 5 / 8 (52 in all);
  - `nw-s20`: 62 / 16 / 10 / 16 (104 in all).

  c40's own sources are scaled down so every kind keeps c40's per-update total.
- **Slot store content**:
  - only simplified paragraphs that hold a slot, written to the plain, full, mixed and initials stores (no error);
  - `slot_probability = 0.9`, `max_slots = 2`, `rare_share = 0.7`;
  - the base source reads 15% of its documents (`document_share`, by `doc_hash(label/slot, id)`), and the colloquial and chat sources read all of theirs;
  - counting and the store build read the same documents.
- **`f_rare` by rule**: going down the `n` words by count, `f_rare` is the count of the word at which the cumulative token share first reaches 95%, and at least 2. Words counted at least that often are common, and the rest are rare. Lexicon words need at least 3 occurrences (`min_count`), since rarer ones are mostly jieba HMM fragments.
- **Replacement rules**: a new word may not already occur in the paragraph or contain the old word. Given-name characters exclude pronouns, function words, numerals, and kinship and title characters (`GIVEN_STOP`).
- **New-word set**:
  - One slot word (every occurrence) is replaced per sentence. `LOC` / `ORG` / `TERM` use only the rare tier of the held-out words, and `PER` uses the held-out synthetic names.
  - Subsets A, B and O share the target sentence and the cluster id:
    - O is the original sentence, which is guard 1;
    - A and O carry no context;
    - B's context is the replaced partner sentence of the same class.
  - The test version is built with the same script (`--split test`) once Loop20M-v2 Phase 0d has frozen the r2 tests. The script refuses to build a test version from r1.
  - The frozen development split holds 146 sentence clusters (fewer than ~300; colloquial 97, public 49; PER 63, LOC 43, TERM 38, ORG 2; overlap screening over 161,684,216 training documents dropped 0 clusters): subset A has 146 sentences (870 inputs), B has 146 sentences (870 inputs), and O has 146 sentences (860 inputs), 1,740 inputs across A+B; the plan continues as registered.

## Results (2026-12-06)

### Stage 1: Replacement Lexicon and Slot Stores

- **Replacement lexicon**: `f_rare = 45`; `LOC` common `3,292` / rare `14,035` / eval `1,853`, `ORG` `694` / `2,217` / `321`, `TERM` `1,978` / `103,048` / `11,682`, synthetic `eval_names` `2,000`.
- **Four slot stores** (all passed the >=80% replacement share gate without tuning `slot_probability = 0.9` or `f_rare`):

| store | pinyin replacement share | plain paragraph replacement share | `slot_context_reuse` |
| --- | ---: | ---: | ---: |
| `zh-slot-base-12k` | 89.9% (476,053 / 529,407) | 90.0% (443,571 / 492,683) | 13,040 |
| `zh-slot-colloq-r1-12k` | 90.0% (572,844 / 636,373) | 90.0% (239,849 / 266,410) | 8,755 |
| `zh-slot-colloq-r2-12k` | 89.9% (303,510 / 337,465) | 90.2% (127,391 / 141,168) | 4,366 |
| `zh-slot-chat2-12k` | 90.0% (484,564 / 538,435) | 90.2% (188,698 / 209,249) | 6,243 |

### Stage 2: 10,000 Updates and Development Evaluation

All three arms continued from `colloq-c40` for 10,000 updates (`seed = 20261206`; validation `plain` loss / `full` loss: `nw-ctrl` `4.2755` / `0.2506`, `nw-s10` `4.2824` / `0.2531`, `nw-s20` `4.2900` / `0.2575`). Paired tests below are against `nw-ctrl` (λ = 1.6, sentence-cluster sign-flip).

#### Primary Metric: `ime-pinyin-zh-newword-v1` (A+B / A / B)

| arm | subset | inputs | rescored Top-1 (vs `nw-ctrl`, +/-, p) | new-word hit (vs `nw-ctrl`, +/-, p) |
| --- | --- | ---: | --- | --- |
| `nw-ctrl` | A+B | 1,740 | 14.7% | 32.0% |
| `nw-ctrl` | A | 870 | 4.6% | 6.8% |
| `nw-ctrl` | B | 870 | 24.7% | 57.1% |
| `nw-s10` | A+B | 1,740 | 16.2% (+1.6, +43/−16, p = 0.0073) | 37.4% (+5.5, +106/−11, p = 5e-05) |
| `nw-s10` | A | 870 | 5.5% (+0.9, +10/−2, p = 0.072) | 9.2% (+2.4, +23/−2, p = 0.0008) |
| `nw-s10` | B | 870 | 26.9% (+2.2, +33/−14, p = 0.037) | 65.6% (+8.5, +83/−9, p = 5e-05) |
| `nw-s20` | A+B | 1,740 | 17.0% (+2.4, +58/−17, p = 0.00065) | 38.2% (+6.2, +125/−17, p = 5e-05) |
| `nw-s20` | A | 870 | 6.0% (+1.4, +14/−2, p = 0.023) | 9.4% (+2.6, +27/−4, p = 0.0009) |
| `nw-s20` | B | 870 | 28.0% (+3.3, +44/−15, p = 0.0093) | 66.9% (+9.8, +98/−13, p = 5e-05) |

#### Guards 1–3 and Reference Metrics

| metric | inputs | `nw-ctrl` | `nw-s10` (vs `nw-ctrl`, +/-, p) | `nw-s20` (vs `nw-ctrl`, +/-, p) |
| --- | ---: | ---: | --- | --- |
| Guard 1: newword `o` rescored Top-1 | 860 | 29.5% | 28.6% (−0.9, +5/−13, p = 0.14, fail) | 28.6% (−0.9, +6/−14, p = 0.14, fail) |
| Guard 2: colloquial dev self-rescored Top-1 | 4,552 | 42.6% | 42.3% (−0.3, +52/−65, p = 0.36, pass) | 42.0% (−0.6, +51/−77, p = 0.062, fail) |
| Guard 3: public pinyin dev self-rescored Top-1 | 3,444 | 56.3% | 55.8% (−0.5, +60/−76, p = 0.32, pass) | 55.7% (−0.6, +69/−91, p = 0.21, fail) |
| Reference: newword `o` new-word hit | 860 | 49.0% | 49.7% (+0.7, +18/−12, p = 0.49) | 49.4% (+0.5, +17/−13, p = 0.69) |
| Reference: `ime-predict-zh-v1` track A Top-3 | 7,200 | 26.9% (1,940 / 7,200) | 26.9% (1,937 / 7,200) | 26.6% (1,917 / 7,200) |

### Decision (Section 5)

- Both `nw-s10` and `nw-s20` beat `nw-ctrl` significantly on the primary `ime-pinyin-zh-newword-v1` A+B rescored Top-1 metric (+1.6 and +2.4 points, p = 0.0073 and 0.00065).
- `nw-s10` dropped 0.9 points on Guard 1 (exceeding the 0.5-point tolerance), and `nw-s20` dropped 0.9, 0.6, and 0.6 points on Guards 1–3 (all exceeding 0.5 points).
- Neither arm cleared all guard gates, so no `-s2` run or local Guard 4 is executed. The plan closes per Section 5, leaving `colloq-c40` unchanged.
