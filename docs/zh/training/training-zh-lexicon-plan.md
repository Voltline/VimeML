# Lexicon-prompted post-training plan (`vimeml-zh-v2-20m`)

Drafted 2026-12-07 and committed before training (preregistered), continuing Section 5.5 of [the new-word slot-replacement plan](training-zh-newword-plan.md). The Chinese version, [docs/zh-CN/zh/training/training-zh-lexicon-plan.md](../../zh-CN/zh/training/training-zh-lexicon-plan.md), is the reference text.

The 12,288 vocabulary and model architecture remain unchanged. Training and evaluation read `development` only.

---

## 1. Background

1. Local [Vime replica](../../../scripts/zh/vime_sim/) measurements in [training-zh-newword-plan.md](training-zh-newword-plan.md) showed that importing target words into the Rime user dictionary barely moves full-pinyin Top-1 on sentences holding those words (`53.7% -> 54.5%`), while a flat client-side bonus produces nearly symmetric gains and losses against a homophone distractor lexicon.
2. Prompt-free slot replacement improved `ime-pinyin-zh-newword-v1` `A+B` Top-1 by `+1.6 / +2.4` points (and context-mentioned `PER` full-pinyin hit rate to `95.2%–96.8%`), but raised rare-character priors without an external cue, causing Guard 1 (`o` original sentences) to drop by `0.9` points and yielding little gain on unseen context-free `TERM` nouns (`+1.6` word-hit points).
3. **Hypothesis**: if up to $K=6$ keystroke-matched user lexicon candidates are injected into the model prefix only when the current keys match the lexicon, and fine-tuning mixes true-word prompts (with distractors) and distractor-only negative prompts (`ce_only`), the model can simultaneously:
   - preserve `colloq-c40` priors whenever the prompt is empty;
   - surface unfamiliar terms and names on first entry using the same prefix-copying mechanism already seen in subset `B`;
   - ignore contextually wrong homophone distractors.

---

## 2. Client Retrieval and Prefix Prompt Format

### 2.1 Dual-Head Prompt Prefix

Using existing single-byte pieces `<0x1E>` (`\x1e`, id `38`) and `<0x1F>` (`\x1f`, id `39`), which lie outside `{4, 5, 6}` and never merge with adjacent Han characters:

- **Header**: `\x1eW1\x1fW2\x1e` (empty string when no lexicon word matches, leaving unprompted calls byte-identical to `colloq-c40`);
- **Task search**: `[BOS, CTX] + encode(header + context) + [READ] + encode(keys) + [OUT] + y + [EOS]`;
- **LM rescoring**: `[BOS] + encode(header + context + candidate)` (sharing the same `common_prefix` cutoff).

Both heads in `gen + 1.6 × lm` observe the exact same header and context. When approaching the `128`-token window, left characters of `context` are trimmed first; trailing header words are dropped only if the header alone exceeds the budget. Raw corpus text strips `\x1e` / `\x1f`.

### 2.2 Keystroke Span Matcher (`LexiconMatcher`)

- Expands 2–6 Han lexicon words across full/zh-ch-sh/initial spellings;
- Computes minimum-abbreviation forward/backward DP `pref` / `suff` over apostrophe-stripped `keys` with total abbreviation cost `tot` (`slack = 0` when `tot == 0` so full-pinyin keys never fire stray abbreviated matches, `slack = 1` otherwise);
- Ranks matched words by `(full_syllables_matched, span_length, word_length)` and keeps at most `max_words = 6`.

---

## 3. Data (`mode = "lexicon"`)

Adds `mode = "lexicon"` to `zh_pinyin_data` (leaving all existing modes byte-identical) across the same four simplified sources (`data-zh-lex-{base,colloq-r1,colloq-r2,chat2}.toml`), seeded `"<key>#lex"` and attached as `ce_only = true` `[[data.extra]]` stores.

### 3.1 Distractor Bank and Held-Out Isolation

- Indexes 2–6 Han words from `vime_pinyin.dict.yaml` and the training split of `zh-slot-lexicon`;
- Strictly excludes all 10% held-out evaluation words (`zh_slot.is_eval` and `eval` lists) and all 2,000 synthetic evaluation person names.

### 3.2 Three-State Prompt Mix and Build Gates

Paragraphs holding valid `zh_slot` tags are sampled into three sub-types (hit samples include `0` distractors with `solo_probability = 0.20`, otherwise `1..6 - |pos|` keystroke-compatible distractors shuffled with the positive words):

| Sub-type | Share | Prompt content | Target $y$ | Role |
| --- | ---: | --- | --- | --- |
| `slot_hit` | `40%` | Replaced slot words (`zh_slot`) + distractors | Replaced text (task & plain) | Zero-frequency names & rare words |
| `real_hit` | `25%` | Original slot/low-freq words present in paragraph + distractors | Unmodified text | Select true lexicon entry over distractors without harming LM fluency |
| `noise_only` | `35%` | **Homophone/initial distractors only** (`1–6` words) | **Original text** (reject header) | Reject plausible but wrong lexicon candidates |

- **Plain-window header masking**: `[BOS] + header_ids + chunk` (`<= 100` body tokens + optional EOS) sets `first = 1 + len(header_ids) > 1`, so `shifted()` skips prefix cropping and masks all header targets to `-100`.
- **Store build gates**: across all four `zh-lex-*-12k` stores, hit share (`slot_hit + real_hit`) must lie in `[0.55, 0.75]`, `noise_only` share in `[0.25, 0.45]`, and `preview.jsonl` must contain `0` held-out evaluation words.

---

## 4. Training Arms

All arms continue from `colloq-c40/final.pt` for `10,000` updates (`512` examples/update, `per_kind`, identical per-kind totals `plain=160, full=96, mixed=128, initials=96, error=32`, LR `5e-5 -> 1e-5`, warmup `500`, seed `20261206`):

| Arm | Lexicon samples/update (`ce_only`) | Notes |
| --- | --- | --- |
| `nw-ctrl` | `0` | Reused 10K continuation control |
| `lex-p15` | `77 / 512` (~`15%`) | Split across the 4 `zh-lex-*` stores by `c40` source share |
| `lex-p25` | `128 / 512` (`25%`) | As above |
| Winner `-s2` | As winner | `seed = 20261207` |

---

## 5. Evaluation (`development` Only)

All paired comparisons use sentence-cluster sign-flip (`λ = 1.6`) against unprompted `nw-ctrl`:

- **Primary**: `ime-pinyin-zh-newword-v1` development (`A+B`, `1,740` inputs) prompted with a `1,000`-word mixed `newword-userdb` (`A` targets, `O` homophones, held-out fillers) vs unprompted `nw-ctrl` (also reporting `A`, `B`, `PER`/`LOC`/`TERM`, and new-word hit).
- **Guards 1–4** (none may be significantly worse with `p < 0.05` and none may drop by `> 0.5` percentage points):
  1. **Guard 1**: `ime-pinyin-zh-newword-v1` `o` (`860` inputs) with empty prompt;
  2. **Guard 2**: `ime-pinyin-zh-colloq-v1` development (`4,552` inputs) with empty prompt;
  3. **Guard 3**: `ime-pinyin-zh-v1` development (`3,444` inputs) with empty prompt;
  4. **Guard 4a (cluster homophone noise)**: `colloq` development prompted with `colloq-noise`, plus `newword` `o` prompted with `newword-userdb` vs unprompted `nw-ctrl`;
  5. **Guard 4b (local `vime_sim` end-to-end, after cluster candidate passes)**: `colloq` development with `noise` lexicon active in both `librime` and `--lexicon-prompt`.
- **References (descriptive only)**: `colloq` prompted with `colloq-hit` (all and ~137 useful-lexicon sentences), prompted zero-shot `nw-ctrl`, and `ime-predict-zh-v1` Track A Top-3 (`7,200` items).

---

## 6. Decision

1. Between `lex-p15` and `lex-p25`, select the arm passing Primary (`diff > 0, p < 0.05`) and all cluster Guards 1–4a with the higher primary Top-1; if neither qualifies, close the plan.
2. Confirm the winner with seed `20261207` (`-s2`) on the exact same cluster criteria; otherwise close the plan.
3. Only after `-s2` clears cluster checks, upload `nw-ctrl`, winner, and `-s2` checkpoints for local `vime_sim` Guard 4b verification before any `r2` test confirmation.

---

## 7. Scope

No 12K tokenizer changes, no Rime C++ changes, no 200M teacher retraining, no `test` or `blind` reads, and no Japanese changes.

---

## Deviations

- **Pre-training `real_hit` held-out isolation fix (2026-12-07, before any training)**: During the initial Stage 1 CPU store build, the `preview.jsonl` isolation gate caught natural paragraph words belonging to `zh_slot`'s 10% `eval` hash split entering `real_hit` prompt headers (`2 / 1 / 1 / 0` preview rows across the four stores; synthetic evaluation names and `slot_hit`/`noise_only` distractor headers had `0` leaks). Before any training began, `DistractorBank.is_heldout` and `zh_pinyin_data._lexicon` were updated so `real_hit` candidates and `lexicon`-mode synthetic names strictly exclude `eval_words` and `zh_slot.is_eval(w)` (falling back to `noise_only` when a paragraph contains only held-out slot words), unit tests were expanded accordingly, stale Stage 1 outputs were removed, and all four `zh-lex-*-12k` stores were rebuilt cleanly on CPU.
