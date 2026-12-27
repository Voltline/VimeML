# On-device evaluation proposal for the next Chinese model

**Pending.** Leave current retraining and release settings unchanged. Revisit after the next weights, tokenizer and decoding contract are fixed. [Study](report.md) · [中文](../../../zh-CN/zh/reports/zh-coreml-inference-study/plan.md)

## Proposed sequence

1. **Measure reuse.** In one Swift extension replay full, abbreviated, mixed and mistyped pinyin plus Rime candidates. Capture B×T, valid positions V, unique histories U, prefix length, steps and snapshot depth. Report padding separately from `1−U/V`. Keep counts only. Include low reuse, variable lengths, backspace edits and window crossings.
2. **Test tree scoring with the original generator first.** Use the new model's standard graph as control. Match quantization, vocabulary, allowed lists, beam, batch budget and Swift buffer lifetimes. Retain score as fallback. Compare direct projection with tiles of 64 and 128 nodes across reuse bands. Verify positional and visibility equivalence before merging histories under new attention mechanisms.
3. **Isolate retention.** Load prefix, scored, score and tree in stages. Compare replacing a function with retaining a fallback. Track load, first request, 200 seconds of typing, warnings and post-session footprint. Measure delta writes, contiguous copies and bytes transferred for the shared arena before reconsidering it.
4. **Decide on integration.** Proposed same-weight checks use absolute errors below 3e-4 per position and 1e-3 per sum, plus ranking and rollback checks. Rotate fresh and repeated loads across processes. Record whole-extension peaks, end usage, first-screen Rime and keystroke p95. Require lower peaks without persistent increases in retention or tail latency. Keep the original path when evidence is weak or mixed. Project confirmation procedures still govern release.

## Why defer narrower attention

**Independent pilot completed.** RTX 5060 Laptop on Windows, rs-p05 teacher. Keep residual width 384, six heads, nine layers and tied vocabulary. Reduce per-head Q/K/V width d by factoring combined QK and VO matrices. Calibration weights the decomposition using layerwise activation second moments from 256 training samples. The 832 arm also prunes FFN channels. Three standard runs of 1,200 steps and one calibrated run of 2,400 steps used 40 examples per step, frozen tied embeddings, teacher targets, labels and final hidden direction loss.

Sample 1,024 validation examples per mode without replacement from zh-colloq-r2-12k, seed 4401. Each pinyin hit requires every unconstrained argmax including EOS to match given the correct history. Plain text reports non-EOS token accuracy. Theoretical KV reduction at matched length and dtype is `1−d/64`.

| Arm | KV saved | Full | Initials | Mixed | Typo | Total /4096 | Plain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0% | 791 | 312 | 505 | 619 | 2227 | 24.45% |
| 48-960 | 25% | 755 | 282 | 464 | 566 | 2067 | 21.81% |
| 32-960 | 50% | 715 | 263 | 468 | 525 | 1971 | 19.91% |
| 48-832 | 25% | 733 | 269 | 450 | 553 | 2005 | 21.54% |
| zero48 | 25% | 764 | 282 | 475 | 571 | 2092 | 21.85% |
| cal48 | 25% | 758 | 285 | 488 | 596 | 2127 | 23.07% |
| zero56 | 12.5% | 778 | 291 | 499 | 606 | 2174 | 23.68% |
| zero60 | 6.25% | 782 | 296 | 507 | 612 | 2197 | 24.17% |

[Counts](data/width.csv). Numeric labels give d and FFN width. zero means calibrated without further training and cal means calibrated then distilled, both with FFN width 960. Even zero60 missed 30 more sequences than the teacher, including 16 on initials. Training budgets confound initialization and step count. If KV dominates the next profile, compare calibrated and uncalibrated width 56 at equal budgets, checking initials, plain text and device vectorization.
