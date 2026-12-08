# Long context and recent-word memory plan (`vimeml-zh-v2-20m`)

Drafted 2026-12-08. The Chinese version, [docs/zh-CN/zh/training/training-zh-context-memory-plan.md](../../zh-CN/zh/training/training-zh-context-memory-plan.md), is the reference text.

This is a research plan. Each phase's arms and decision rules are preregistered before training (written into the Preregistration section here and committed first). Every phase reads development only: no test, and no dialogue or document the r2 tests use.

The model window stays at 128 tokens; the architecture and the Core ML package shapes do not change.

## 1. Background

`rs-p05` from the [new-word reuse plan](training-zh-newword-reuse-plan.md) learned to copy a new word that appeared earlier: on development, new-word set B rescored Top-1 +6.0 points, and name new-word hit on B rose from 63.8% to about 90%. Two things limit that gain:

1. **Vime passes 64 characters of context** (`sentenceContext` limit 64). The 128-token window could hold more:
   - Chinese runs about 1.33 characters per token;
   - with typical input (keys about 11 tokens, output about 5) the context budget is about 110 tokens, about 150 characters;
   - with long input (p90: keys 24, output 11 tokens) it is about 90 tokens, about 120 characters.
   Pinyin samples were trained with contexts cut at 1–96 characters, so anything up to 96 is inside the training distribution.
2. **The keyboard sees only the text left of the cursor in the current field.** A name typed in the previous message is gone in the next one.

The [lexicon-prompted plan](training-zh-lexicon-plan.md) (5.5) showed something else: prefixing candidate words as a prompt lifts first-time new words a lot (new-word set A 4.6% → 28.7%). But its prompts came from keystroke-matched user lexicons, mostly homophone distractors, which cost 8.0 points on the colloquial set under a homophone-noise lexicon, and the plan closed. It also has a deployment problem: the prompt changes with every key, so placed before the context it forces the context KV prefix to be rebuilt on each key.

This plan joins the two lines:

- **Phase 1, long context**: Vime passes more context characters, same window.
- **Phase 2, recent-word memory**: the prompt source changes from "keystroke-matched lexicon" to "low-frequency words the user recently committed". This has two advantages:
  - high hit rate and little noise, because these are the words the user is actually using;
  - the memory does not change while the user types, so it can sit in front without breaking KV prefix reuse.

## 2. Phase 0: measurements, no training

| ID | What | Where |
| --- | --- | --- |
| 0a | Read the Vime code to establish how context is obtained (how much `documentContextBeforeInput` usually gives), where the 64-character limit sits, and what happens when the prompt exceeds 128 tokens (context trimmed or generation dropped). Read only, no changes. | Vime session |
| 0b | For 5.5's homophone-noise lexicon on colloquial development: the share of inputs that actually got a match, and the drop on matched inputs only. This bounds the keystroke-matched lexicon route. | Cluster (existing runs, no new model runs) |
| 0c | On the Mac, with the `rs-p05` kvbatch v4 package: `prompt_prefix` at 48 / 80 / 110 context tokens, and with a further ~30-token memory head in front. | Mac |

**Condition for Phase 1**: 0a confirms Vime can obtain more than 64 characters of context (otherwise Phase 1 stops and only Phase 2 proceeds).

## 3. Phase 1: long context (no training first)

### 3.1 Distance-bucketed reuse set `ime-pinyin-zh-newword-dist-v1` (development only)

Built from the B subset of `ime-pinyin-zh-newword-v1` development: the target sentence is unchanged; between the partner sentence (already carrying the same new word) and the target, filler sentences from the same source's development are inserted so the first occurrence sits about **30 / 80 / 130 characters** before the cursor. A "no partner, same-length filler only" bucket is the control.

- Fillers are sentences without slots, with their records' readings;
- build, overlap screening and freezing follow the new-word set; only the manifest is committed.

### 3.2 Evaluation

`colloq-c40` and `rs-p05` with context limits 64 / 96 / 150 characters, left-trimmed to the token budget as in the training code. Reported per distance bucket: rescored Top-1 and new-word hit, plus:

- colloquial and public pinyin development rescored Top-1 under the three limits (their contexts are at most 64 characters, so they should not move; this checks the implementation);
- the 0c latencies.

### 3.3 Decision

- `rs-p05` significantly better with the 150 limit than with 64 on the 80 and 130 buckets (sentence-cluster sign-flip, p < 0.05), with the check sets unchanged: recommend that Vime raise the limit.
  - 96 is inside the training distribution and can be used directly;
  - 150 first needs the continuation in 3.4.
- Only 96 helps: recommend 96 only.
- Neither is significant: Phase 1 ends and Vime keeps 64.

### 3.4 Optional continuation `rs-ctx150`

Continue `rs-p05` with the pinyin samples' `max_context_characters` raised from 96 to 150, otherwise as `rs-p05`. Control: `rs-p05` continued for the same updates at 96. Run only if 3.3 shows 150 is worth it; arms and rules preregistered before training.

### 3.5 Client requirements (implemented on the Vime side)

- context limit set to the chosen value;
- when the prompt exceeds 128 tokens, left-trim the context to the token budget and still generate;
- a new handoff fixture with long-context cases.

## 4. Phase 2: recent-word memory

### 4.1 What the memory is (client semantics)

- **Source**: low-frequency words in text the user recently committed: 2–6 Han characters, not in the common-word list (same threshold as `zh_slot`'s `f_rare`). Only the user's own typing; imported lexicons are not a source.
- **Capacity**: at most 8 words, ordered by last use; evicted after a retention period (for example 7 days) or past capacity.
- **Stable**: within an input field the memory does not change while the user types; it updates only after a commit. So the memory head can sit in front and form one reusable KV prefix together with the context.
- **Privacy**: stored on the device only, never uploaded or logged, clearable in one step. Whether it is on by default is a product decision. iOS does not give secure (password) fields to keyboards.

### 4.2 Format

5.5's prompt format (`\x1e word1 \x1f word2 \x1e`, vocabulary unchanged) in the same place:

- **Generation**: `[BOS, CTX] + encode(memory head + context) + [READ] + keys + [OUT] + y + [EOS]`;
- **LM scoring**: `[BOS] + encode(memory head + context + candidate)`.

With an empty memory the input is byte-identical to today's. The memory head uses context budget; when too long, the context is trimmed first, then memory words are dropped oldest first.

### 4.3 Training data: `mode = "memory"`

Document order stands in for "words typed recently": for a target paragraph, the memory takes low-frequency and slot words from **earlier paragraphs** of the same document (outside the current context window); for dialogues, earlier turns of the same speaker. Three sample types:

| Type | Target share (fixed at preregistration) | Memory | Target |
| --- | ---: | --- | --- |
| `mem_hit` | about 40% | holds a new word of the target: a slot-replaced synthetic name or rare word, replaced consistently in the earlier paragraph and the target; plus 0–7 other earlier low-frequency words | replaced text |
| `mem_miss` | about 40% | only earlier low-frequency words unrelated to the target | original text |
| `mem_empty` | about 20% | empty | original text |

- Training uses only the train part of the `zh_slot` lexicon; no held-out word or eval name enters training.
- As in the reuse plan, the memory head carries no loss in plain windows.

### 4.4 Arms

Continue `rs-p05` for 10,000 updates with the reuse plan's settings:

- `mem-ctrl`: no memory samples, to separate the effect of more training;
- `mem-p10`: about 10% memory samples per update, `ce_only`;
- `mem-p20`: about 20%;
- a second seed for the winner.

Exact numbers are preregistered before training.

### 4.5 Evaluation (development)

- **Primary**: `ime-pinyin-zh-newword-mem-v1`: A-subset targets of new-word development, no context, an 8-word memory head holding the target's new word plus 7 held-out low-frequency words drawn from other records, in random order. Rescored Top-1 and new-word hit, against the same model without a memory head.
- **Guards (the crux)**:
  1. **Unrelated memory**: new-word `o`, colloquial and public pinyin development with an 8-word memory head of unrelated low-frequency words (from other records). Against the same model without a memory head: no significant drop and no drop above 0.5 points.
  2. **Homophone memory**: the memory head holds a low-frequency word homophonous with, but different from, a word of the target sentence. Worst case, descriptive only, no decision; if the drop approaches 5.5's size, the conclusion says so.
  3. **Empty memory**: new-word `o`, colloquial and public pinyin development without a memory head, against `mem-ctrl`, under the reuse plan's Guard 1–3 rules.
  4. The local Vime replica noise-lexicon guard, as in the reuse plan (empty memory).
- **Reference**: B subset (with context) with and without memory; `rs-p05` zero-shot with a memory head.

### 4.6 Decision and after

- Primary significantly up and Guards 1, 3 and 4 pass: move to client integration. Vime implements the memory store and head; Mac and device latency and memory are measured; then test confirmation. A confirmation on r2 would be r2's second use and is recorded as such.
- Guard 1 fails: even "words the user just typed" lead the model astray, the memory route ends and the results are recorded.

## 5. Order and dependencies

1. `rs-p05` test confirmation completes first; every phase here starts from or compares against `rs-p05`.
2. The three Phase 0 items run in parallel.
3. Phase 1 needs no training and goes first; Phase 2 needs a new data mode and training and follows.
4. If both phases pass, the client changes can go in one handoff: context limit, trimming rule, memory store and memory head.

## 6. Risks

- **Constructed evaluation**: the distance set and the memory set are synthetic (partner and filler sentences, randomly drawn eval words); real hit and noise rates will differ. Phase 2 Guards 1 and 2 bound the effect of noise.
- **Capacity**: a 20M model may use distant information weakly, so Phase 1 may find no difference. That is itself the answer: keep 64.
- **Privacy and product**: recent-word memory stores words the user typed, on the device. Whether to build it and whether it is on by default are product decisions, not judged here.

## Not in this plan

- changing the 128-token window, the position encoding or the Core ML package shapes;
- prompts from imported lexicons (5.5 is closed; imported lexicons stay with Rime);
- changes to Vime code from this repository (client changes are made on the Vime side);
- Japanese.

## Preregistration

(Each phase's arms, data mix and decision rules go here before its training, committed first.)

## Deviations

(Recorded by date.)
