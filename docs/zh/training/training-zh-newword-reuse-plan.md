# New-word reuse augmentation plan (`vimeml-zh-v2-20m`)

Drafted 2026-12-07 and committed before training (preregistered). The Chinese version, [docs/zh-CN/zh/training/training-zh-newword-reuse-plan.md](../../zh-CN/zh/training/training-zh-newword-reuse-plan.md), is the reference text.

This plan follows the [new-word slot-replacement augmentation plan](training-zh-newword-plan.md). It changes only the training data; architecture, export and client stay as they are. Training and evaluation read development only.

## 1. Background

Development results of the slot-replacement plan (its Results section):

- The primary metric rose: new-word set A+B rescored Top-1 +1.6 / +2.4 points for `nw-s10` / `nw-s20`, new-word hit +5.5 / +6.2 points.
- The guards failed: original sentences −0.9 points; for `nw-s20` the colloquial and public pinyin sets −0.6 points each. All six guard differences are negative, and validation `plain` loss rises with the slot share (4.2755 → 4.2824 → 4.2900).
- The gain sits mostly in "mentioned before" (B): new-word hit +8.5 / +9.8 points on B against +2.4 / +2.6 on A. By class, names give about 80% of the net new hits; terms barely move.
- The loss on original sentences is mostly in name slots (full pinyin 73.0% → 69.8%).

Reading: the gain has two sources.

1. **Reuse**: the new word appeared earlier and is copied later. This drives B.
2. **Looser prior**: getting a new word right at its first occurrence requires raising the probability of rare strings in general. This drives A, and it is what costs the original and ordinary sentences.

## 2. Hypothesis

If loss is taken only **after** a new word has already appeared, the model learns "strings seen earlier are copied later", not "rare strings are more likely". Expected:

- B keeps most of the gain;
- A barely moves;
- original sentences, the colloquial set and the public pinyin set no longer drop.

## 3. Data: a reuse variant of the `zh_pinyin_data` slot mode

A switch `[slot] reuse = true` on `mode = "slot"`. Without it the slot stores are byte-identical to the current ones. The replacement lexicon is the existing `zh-slot-lexicon` (same `lexicon.json`, same sha), not rebuilt.

### 3.1 Replacement

- **Classes**: `PER`, `LOC` and `ORG` only, no `TERM` (terms gave almost nothing in the slot run and are mostly common nouns).
- **Probability**: in reuse mode every eligible paragraph is replaced (`slot_probability = 1.0`); unreplaced paragraphs only duplicate the base data.
- Other rules (2–6 Han characters, aligned to Rime segments, every occurrence replaced alike, forced readings, train part of the lexicon only) are as in slot mode.

### 3.2 Reuse sources

1. **In-paragraph reuse**: a slot word occurring at least twice in a paragraph; after replacement, positions after the first occurrence are training targets.
2. **Partner reuse**: when the slot word occurs once, take a sentence holding a slot of the same class from paragraphs the same worker processed recently (the partner), replace its slot with the same new word, and put it at the front of the context. The partner buffer keeps the last 256 sentences per class; the pick uses the sample's own rng, so builds are reproducible. Partners come from training corpora only.

`partner_share` (default 0.5) is the target share of partner samples among reuse samples; when in-paragraph reuse runs short, partner samples fill up.

### 3.3 Samples

- **Pinyin samples** (full / mixed / initials): `require` points at a **non-first** occurrence of the new word. After context trimming (past `encode`'s `removed`) the context must hold the first occurrence; otherwise redraw up to 8 times, then skip and count. The output must not hold a replaced word absent from the context.
- **Plain samples**: the window starts at or before the first occurrence (at the partner sentence for partner samples); `first` is set to the position after the last token of the first occurrence, so loss covers only later tokens. The window must hold the new word again after the first occurrence, otherwise it is skipped.
- **Stats** (in the store manifest): samples per source (in-paragraph / partner) and class, skips for a context without the first occurrence, skipped plain windows, mean context length of reuse samples.

### 3.4 Stores

Four data configs `configs/zh/data-zh-reuse-{base,colloq-r1,colloq-r2,chat2}.toml`, copied from the matching `data-zh-slot-*` with `reuse = true`, `partner_share = 0.5`, `classes = ["PER", "LOC", "ORG"]`, output `zh-reuse-*-12k`. The base `document_share` may be raised (for example to 0.5) for sample volume.

**Build gates**:

- in every store, the replaced word appears in the trimmed context of 100% of pinyin samples;
- in plain windows no token before the end of the first occurrence carries loss (unit test plus a build-time spot check);
- zero held-out eval words and eval names in the preview;
- at least 260,000 reuse samples over the four stores (`rs-p10` draws 520,000, so at most about two passes). If short, raise `document_share` first, then `partner_share`, and record it under Deviations.

## 4. Arms

All arms continue from `colloq-c40` final (sha256 `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027`): 10,000 updates of 512 samples, per-kind totals as in c40; LR 5e-5 → 1e-5, warmup 500; teacher, α and temperature as in c40; seed `20261206`.

| Arm | Reuse samples per update (`ce_only`) | Notes |
| --- | --- | --- |
| `nw-ctrl` | 0 | the control already trained in the slot plan (same start, settings and seed), not retrained |
| `rs-p05` | 26 (about 5%) | split over the four stores by c40 source shares: 16 / 4 / 2 / 4 |
| `rs-p10` | 52 (about 10%) | 31 / 8 / 5 / 8, as in `nw-s10` |
| winner `-s2` | as the winner | seed `20261207` |

The c40 sources shrink in proportion, as for `nw-s10`. Configs: `configs/zh/train-zh-pinyin-rs-{p05,p10}.toml`.

## 5. Evaluation

Development only. Every comparison is paired against `nw-ctrl`, λ = 1.6, sentence-cluster sign-flip.

- **Primary**: rescored Top-1 on the **B subset** of `ime-pinyin-zh-newword-v1` development (870 inputs, 146 clusters).
- **Descriptive** (not used for decisions): A and A+B rescored Top-1; new-word hit on A and B; splits by class and input form; comparison with `nw-s10` / `nw-s20`; prediction track A Top-3.
- **Guards**, as in the slot plan: against `nw-ctrl`, none may drop significantly (diff < 0 and p < 0.05) or by more than 0.5 points.
  1. new-word set original sentences `o`, rescored Top-1;
  2. colloquial development, self-rescored Top-1;
  3. public pinyin development, self-rescored Top-1;
  4. local Vime replica, colloquial development with the homophone-noise lexicon imported (run locally, final candidates only).

## 6. Decisions

1. Of `rs-p05` and `rs-p10`, among arms whose B Top-1 is significantly above `nw-ctrl` and that pass Guards 1–3, pick the one with the higher B; if neither passes, the plan ends and the results are recorded.
2. The winner's `-s2` is judged by the same rule; if it fails, the plan ends.
3. After `-s2` passes, the final.pt of `nw-ctrl`, the winner and `-s2` go to the local run for Guard 4. If that passes, confirmation follows the v2-20m process (the r2 tests frozen in Loop20M-v2 Phase 0d plus the new-word test version) and Mac Core ML alignment.
4. Deployment swaps only the model file; the client does not change.

## 7. Risks

- **Evaluation built like training**: B's context is also "a same-class partner sentence replaced with the same new word", the same construction as partner reuse in 3.2. Words do not overlap (training uses the train part of the lexicon, evaluation the held-out words and eval names), but the construction does, so B may overstate reuse in real conversation. The results report the in-paragraph and partner shares of the reuse samples for reading.
- **Sample size**: B has only 146 clusters; in the slot run `nw-s10` gained +2.2 points on B at p = 0.037. A smaller effect may go undetected; that ends the plan, without enlarging the set and retesting.
- **Few reuse samples**: in-paragraph reuse is rare (only about 1%–2.5% of pinyin samples in the slot stores reuse their context), so partner samples carry most of the volume; the gate in 3.4 bounds repetition.

## Not in this plan

- Client changes and lexicon prompts (see the [lexicon-prompted post-training plan](training-zh-lexicon-plan.md), run in parallel as research);
- term slots;
- Japanese.

## Deviations

- No data-stage deviation (the four `zh-reuse-*-12k` stores hold `934,436` training reuse samples, clearing the `260,000` gate without raising `document_share` or `partner_share`).
- **Mac Core ML alignment moved before test confirmation (2026-12-08)**: the r2 tests are not frozen yet, so the `rs-p05` Core ML build and alignment ran first, as for c40; results in [mac-zh-v2-20m-rs-p05.md](../mac/mac-zh-v2-20m-rs-p05.md) (all pass, search displayed top 1 124/125). Test confirmation is unchanged.

## Results (2026-12-07)

### Stage 1: Four Reuse Stores (`zh-reuse-*-12k`)

Across all four stores, `934,436` training reuse examples were built (clearing the `>= 260,000` gate): `139,346` (`14.9%`) in-paragraph reuse and `795,090` (`85.1%`) partner reuse; by class, `678,491` `PER` (`72.6%`), `242,803` `LOC` (`26.0%`), and `13,142` `ORG` (`1.4%`). Every store passed all Section 3.4 gates (`100%` pinyin context first-occurrence check plus `1,509–1,514` pinyin and `1,007–1,019` plain-window mask spot checks per store; `0` held-out words/names in `preview.jsonl`):

| store | train examples (`plain / full / mixed / initials`) | total | in-paragraph / partner | `PER / LOC / ORG` | gates |
| --- | --- | ---: | ---: | --- | --- |
| `zh-reuse-base-12k` | `133,881 / 37,759 / 37,764 / 37,412` | `246,816` | `23.7%` / `76.3%` | `163,504 / 74,780 / 8,532` | pass |
| `zh-reuse-colloq-r1-12k` | `102,846 / 65,737 / 65,925 / 65,899` | `300,407` | `13.8%` / `86.2%` | `241,162 / 58,053 / 1,192` | pass |
| `zh-reuse-colloq-r2-12k` | `54,988 / 35,503 / 35,868 / 35,387` | `161,746` | `12.9%` / `87.1%` | `130,014 / 31,108 / 624` | pass |
| `zh-reuse-chat2-12k` | `71,687 / 51,173 / 51,206 / 51,401` | `225,467` | `8.2%` / `91.8%` | `143,811 / 78,862 / 2,794` | pass |

### Stage 2: 10,000 Updates, Winner Confirmation, and Development Evaluation

`rs-p05` and `rs-p10` finished `10,000` updates from `colloq-c40` (`seed = 20261206`), followed by confirmation run `rs-p05-s2` (`seed = 20261207`); validation `plain` / `full` loss: `nw-ctrl` `4.2755` / `0.2506`, `rs-p05` `4.2810` / `0.2504`, `rs-p10` `4.2862` / `0.2508`, `rs-p05-s2` `4.2708` / `0.2509`. All paired tests are against `nw-ctrl` (λ = 1.6, sentence-cluster sign-flip).

#### Primary and Descriptive Metrics: `ime-pinyin-zh-newword-v1` (B / A / A+B)

| arm | subset | inputs | rescored Top-1 (vs `nw-ctrl`, +/−, p) | new-word hit (vs `nw-ctrl`, +/−, p) |
| --- | --- | ---: | --- | --- |
| `nw-ctrl` | `B` | 870 | `24.7%` | `57.1%` |
| `nw-ctrl` | `A` | 870 | `4.6%` | `6.8%` |
| `nw-ctrl` | `A+B` | 1,740 | `14.7%` | `32.0%` |
| `nw-s10` | `B` | 870 | `26.9%` (`+2.2`, `+33/−14`, `p = 0.037`) | `65.6%` (`+8.5`, `+83/−9`, `p = 5e-05`) |
| `nw-s20` | `B` | 870 | `28.0%` (`+3.3`, `+44/−15`, `p = 0.0093`) | `66.9%` (`+9.8`, `+98/−13`, `p = 5e-05`) |
| `rs-p05` | `B` | 870 | `30.7%` (`+6.0`, `+62/−10`, `p = 5e-05`) | `72.9%` (`+15.7`, `+144/−7`, `p = 5e-05`) |
| `rs-p05` | `A` | 870 | `4.7%` (`+0.1`, `+2/−1`, `p = 1.0`) | `7.1%` (`+0.3`, `+4/−1`, `p = 0.38`) |
| `rs-p05` | `A+B` | 1,740 | `17.7%` (`+3.0`, `+64/−11`, `p = 5e-05`) | `40.0%` (`+8.0`, `+148/−8`, `p = 5e-05`) |
| `rs-p10` | `B` | 870 | `31.1%` (`+6.4`, `+70/−14`, `p = 5e-05`) | `77.2%` (`+20.1`, `+179/−4`, `p = 5e-05`) |
| `rs-p10` | `A` | 870 | `4.7%` (`+0.1`, `+2/−1`, `p = 1.0`) | `7.4%` (`+0.6`, `+8/−3`, `p = 0.23`) |
| `rs-p10` | `A+B` | 1,740 | `17.9%` (`+3.3`, `+72/−15`, `p = 5e-05`) | `42.3%` (`+10.3`, `+187/−7`, `p = 5e-05`) |
| `rs-p05-s2` | `B` | 870 | `31.1%` (`+6.4`, `+68/−12`, `p = 5e-05`) | `75.5%` (`+18.4`, `+167/−7`, `p = 5e-05`) |
| `rs-p05-s2` | `A` | 870 | `4.3%` (`−0.3`, `+1/−4`, `p = 0.37`) | `6.7%` (`−0.1`, `+6/−7`, `p = 1.0`) |
| `rs-p05-s2` | `A+B` | 1,740 | `17.7%` (`+3.0`, `+69/−16`, `p = 0.0001`) | `41.1%` (`+9.1`, `+173/−14`, `p = 5e-05`) |

Subset `B` breakdown by class and input form (rescored Top-1 / new-word hit):

- **By class**: `rs-p05` / `rs-p10` / `rs-p05-s2` on `PER` `37.6%` (`89.7%`) / `38.4%` (`94.2%`) / `39.4%` (`93.1%`) (`nw-ctrl` `27.8%` / `63.8%`), `LOC` `31.6%` (`71.5%`) / `31.6%` (`76.2%`) / `30.9%` (`73.8%`), `TERM` `18.3%` (`47.3%`) / `18.8%` (`50.4%`) / `17.9%` (`49.1%`), `ORG` `25.0%` (`50.0%`) / `25.0%` (`66.7%`) / `25.0%` (`50.0%`).
- **By form**: `rs-p05` / `rs-p10` / `rs-p05-s2` on `full` `67.1%` (`91.8%`) / `69.2%` (`92.5%`) / `69.2%` (`93.2%`), `mixed` `26.8%` (`72.8%`) / `27.2%` (`77.3%`) / `27.2%` (`76.0%`), `initials` `9.6%` (`54.1%`) / `8.9%` (`61.6%`) / `8.9%` (`56.2%`).

#### Guards 1–3 and Prediction Reference

| metric | inputs | `nw-ctrl` | `rs-p05` | `rs-p10` | `rs-p05-s2` |
| --- | ---: | ---: | --- | --- | --- |
| Guard 1: new-word `o` rescored Top-1 | 860 | `29.5%` | `29.3%` (`−0.2`, `+5/−7`, `p = 0.78`, pass) | `29.0%` (`−0.6`, `+8/−13`, `p = 0.43`, fail) | `29.3%` (`−0.2`, `+6/−8`, `p = 0.81`, pass) |
| Guard 2: colloquial dev self-rescored Top-1 | 4,552 | `42.6%` | `42.5%` (`−0.1`, `+48/−52`, `p = 0.80`, pass) | `42.4%` (`−0.2`, `+54/−61`, `p = 0.64`, pass) | `42.3%` (`−0.3`, `+67/−79`, `p = 0.45`, pass) |
| Guard 3: public pinyin dev self-rescored Top-1 | 3,444 | `56.3%` | `56.4%` (`+0.1`, `+61/−59`, `p = 0.94`, pass) | `56.1%` (`−0.2`, `+64/−72`, `p = 0.62`, pass) | `56.2%` (`−0.1`, `+74/−76`, `p = 0.95`, pass) |
| Ref: `ime-predict-zh-v1` Track A Top-3 | 7,200 | `26.9%` (`1,940`) | `26.7%` (`1,924`) | `26.8%` (`1,932`) | `26.7%` (`1,919`) |

### Decision (Section 6)

- `rs-p05` beats `nw-ctrl` on primary subset `B` (`30.7%`, `+6.0`, `p = 5e-05`) and clears all of Guards 1–3; `rs-p10` reaches `31.1%` (`+6.4`, `p = 5e-05`) on `B` but drops `0.6` points on Guard 1 (`> 0.5` ceiling) and fails.
- Confirmation seed `rs-p05-s2` also clears `nw-ctrl` on `B` (`31.1%`, `+6.4`, `p = 5e-05`) and passes Guards 1–3 (`−0.2` / `−0.3` / `−0.1` points).
- Per Section 6.3, `nw-ctrl`, `rs-p05`, and `rs-p05-s2` proceed to the local Guard 4 run; if passed, confirmation moves to `r2` tests and Mac Core ML alignment.

### Guard 4: local Vime replica with the homophone-noise lexicon (2026-12-08)

Colloquial development, 4,552 inputs (770 full pinyin, 3,782 abbreviated), with the 882 homophone-noise words of Section 1 of the slot plan imported into the Rime user dictionary, generation-first race order. The models run in PyTorch FP32; the sha256 of the three final.pt files match the upload manifest. Top-1 is rank = 1; paired against `nw-ctrl` with the sentence-cluster sign-flip.

| Arm | Subset | Inputs | `nw-ctrl` | Arm (diff, +/−, p) |
| --- | --- | ---: | ---: | --- |
| `rs-p05` | all | 4,552 | `38.77%` | `38.88%` (`+0.11`, `+47/−42`, `p = 0.72`, pass) |
| `rs-p05` | full | 770 | `71.04%` | `71.30%` (`+0.26`, `+7/−5`, `p = 0.78`) |
| `rs-p05` | abbreviated | 3,782 | `32.21%` | `32.28%` (`+0.08`, `+40/−37`, `p = 0.85`) |
| `rs-p05-s2` | all | 4,552 | `38.77%` | `38.60%` (`−0.18`, `+60/−68`, `p = 0.60`, pass) |
| `rs-p05-s2` | full | 770 | `71.04%` | `70.78%` (`−0.26`, `+8/−10`, `p = 0.82`) |
| `rs-p05-s2` | abbreviated | 3,782 | `32.21%` | `32.05%` (`−0.16`, `+52/−58`, `p = 0.69`) |

Both `rs-p05` and `rs-p05-s2` pass Guard 4. Per Section 6.3, next come test confirmation (once Loop20M-v2 Phase 0d freezes the r2 colloquial and public pinyin tests and the new-word test version is built from them) and Mac Core ML alignment. `colloq-c40` stays deployed until confirmation passes.
