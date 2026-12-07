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

(Changes before or during training are recorded here by date.)
