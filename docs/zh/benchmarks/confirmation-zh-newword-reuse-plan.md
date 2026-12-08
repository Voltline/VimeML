# rs-p05 test confirmation plan (new-word reuse, `vimeml-zh-v2-20m`)

> Run on 2026-12-08 (run-01): passed; see the [confirmation report](../reports/zh-newword-reuse-confirmation-20261208/report.md).

Drafted 2026-12-08 and committed before the r2 tests are built (preregistered). The Chinese version, [docs/zh-CN/zh/benchmarks/confirmation-zh-newword-reuse-plan.md](../../zh-CN/zh/benchmarks/confirmation-zh-newword-reuse-plan.md), is the reference text.

## Question

Can `rs-p05`, the winning arm of the [new-word reuse augmentation plan](../training/training-zh-newword-reuse-plan.md), replace the deployed `colloq-c40` as `vimeml-zh-v2-20m`?

- On unseen test sentences, do new words mentioned earlier rank better?
- On the colloquial set, the public pinyin set and original sentences without new words, is there no significant regression?

Development results (against `nw-ctrl`): new-word set B rescored Top-1 +6.0 points (p = 5e-05), +6.4 for the second seed; Guards 1–4 all within 0.5 points and not significant. Mac Core ML alignment passed ([mac-zh-v2-20m-rs-p05.md](../mac/mac-zh-v2-20m-rs-p05.md)).

## Comparison

`colloq-c40` (deployed, sha256 `0ec5ffb1…1027`) → `rs-p05` (sha256 `31f52f2b…8cbc`). Each side rescored with its own scores, λ = 1.6, search as on development (Vime search, beam 16 per key position, top 10).

`nw-ctrl` and `rs-p05-s2` are descriptive only.

## Test sets (built in Phase 0d, opened here for the first time)

Built and frozen per Section 4.1 of the [Loop20M-v2 plan](../training/training-zh-loop20m-v2-plan.md):

- **`ime-pinyin-zh-colloq-v1-r2`**: the r1 pipeline (`prepare_pinyin_colloq_zh.py`), new seed `20261208`, excluding every dialogue and document either r1 split used; no Tieba, quotas lccc 600, r1 600, Douban 400, MMChat 400.
- **`ime-pinyin-zh-v1-r2`**: the r1 pipeline (`prepare_pinyin_ime_zh.py`), new seed `20261208`, excluding every dialogue either r1 split used.
- Both are overlap-screened against all training corpora and then frozen, half development and half test. The corpora are export-r1 and export-r2 train, the three colloquial exports, lccc-v2 train and the three chat-ext-v2 train files: every source `rs-p05` and its slot and reuse stores read.
- **`ime-pinyin-zh-newword-v1` test version**: `prepare_newword_zh.py build --split test` from the test splits of the two r2 sets, same seed `20261206` and the same held-out lexicon; screened the same way, then frozen.

The three manifests (counts and sha256 only) are committed before any test is opened.

## Hypotheses and decision

Tests are sentence-cluster sign-flip tests, 20,000 permutations, two-sided, α = 0.05.

**Primary H1**: all inputs of the **B subset** of the new-word test version, `colloq-c40` → `rs-p05`, rescored Top-1, difference > 0 and p < 0.05.

**Guards** (all must hold: no difference < 0 with p < 0.05):

1. `ime-pinyin-zh-colloq-v1-r2` test, all inputs, rescored Top-1;
2. `ime-pinyin-zh-v1-r2` test, all inputs, rescored Top-1;
3. the **o subset** of the new-word test version (original sentences, no replacement), rescored Top-1.

One primary hypothesis, no multiple-comparison correction.

**Reading**:

- **Pass**: `rs-p05` becomes `vimeml-zh-v2-20m`. Vime swaps the same-named resource per the Vime part of the [c40 brief](../mac/mac-zh-v2-20m-colloq.md) and runs the fixture gate (displayed top 1 ≥ 123/125) and the iPhone 13 Pro device checks.
- **Fail**: `colloq-c40` stays `vimeml-zh-v2-20m`; the r2 tests count as used once.

## Descriptive report (no decisions)

- New-word test version: A and A+B rescored Top-1, new-word hit on A and B, by class and input form;
- the two r2 tests: Top-1, Top-3 and rescored Top-1 by input form;
- the same paired tables for `nw-ctrl` and `rs-p05-s2` against `colloq-c40`;
- the same tables on the two r2 development splits (r2 development is descriptive only).

## Procedure

Runs on the cluster; test texts stay in ignored directories there, and the report publishes only summary numbers.

1. Commit this plan and the run code. At run time the script checks that they are committed and unmodified and that every registered file (the three frozen manifests, the two checkpoints) matches its sha256.
2. **Preflight**: regenerate `rs-p05` on `ime-pinyin-zh-newword-v1` development and `ime-pinyin-zh-colloq-v1-r1` development and compare rescored Top-1 hits input by input with the rows judged in the reuse plan. If more than 0.5% of inputs flip or Top-1 moves by more than 0.2 points, the tests are not opened.
3. Write the consumption record, then generate both sides on the three tests, compute the decision and write `summary.json`.
4. Run once. If a technical failure stops the run before `summary.json` is written, it may be rerun under the same plan and recorded in the consumption record; never rerun to change a result.

## Relation to Loop20M-v2

The r2 tests were meant for the Loop20M-v2 Phase 3 confirmation. This plan uses them once first. A later Loop20M-v2 confirmation would be their second use, against the model deployed then; if this confirmation passes, that baseline is `rs-p05`.

## Limits

- The new-word replacements are held-out words and synthetic names, and B's context is a same-class partner sentence with the same new word, the same construction as partner reuse in training (Section 7 of the reuse plan).
- Only one seed (`rs-p05`) is confirmed; `rs-p05-s2` agreed on development and is descriptive here.
- Colloquial readings are automatic, agreed by three tools, without human review.
