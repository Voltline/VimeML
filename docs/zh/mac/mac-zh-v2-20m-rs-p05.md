# vimeml-zh-v2-20m candidate rs-p05: Core ML build and alignment (Mac)

The Chinese version, [docs/zh-CN/zh/mac/mac-zh-v2-20m-rs-p05.md](../../zh-CN/zh/mac/mac-zh-v2-20m-rs-p05.md), is the reference text.

`rs-p05` is the winning arm of the [new-word reuse augmentation plan](../training/training-zh-newword-reuse-plan.md): `colloq-c40` continued for 10,000 updates, passing Guards 1–4 on development. Test confirmation waits for Loop20M-v2 Phase 0d to freeze the r2 tests, so the Mac Core ML alignment runs first; against the order of Section 6.3 of the plan (test confirmation, then Mac alignment) this is recorded as a plan deviation. `colloq-c40` stays deployed, and nothing goes to Vime this time.

Shape, tokenizer, prompt format and decoding contract are exactly `colloq-c40`'s, so this is the [c40 brief](mac-zh-v2-20m-colloq.md) run again with new weights: recipe, variant, search and gates unchanged.

## Model and handoff

| Item | Value |
| --- | --- |
| Source checkpoint | `artifacts/models/tiny-zh13-12k-pinyin-rs-p05/final.pt`, step 10,000, SHA256 `31f52f2b…8cbc` |
| Inference bundle | `artifacts/releases/vimeml-zh-v2-20m-rs-p05/inference/` (`deployment.pt` SHA256 `6c3ea742…1801`) |
| FP32 fixtures | `outputs/deployment/vimeml-zh-v2-20m-rs-p05-fp32-input/` |
| Generation fixture | `outputs/vime-fixtures/zh-generation-v2-20m-rs-p05-task-r1/` (c40's 125 cases, identical `prompt_ids`; 20 rescored top 1 differ from c40) |
| Handoff ZIP | `zh-v2-20m-rs-p05-handoff-20261208.zip`, 104,972,448 bytes, SHA256 `93fa02b3…bc85`, 11 files; `SHA256SUMS` passed on the Mac |

`scripts/zh/deployment/prepare_zh_v2_20m.py --model rs-p05` rebuilds every file in the ZIP.

## Mac result (2026-12-08)

**Alignment** (gate 3e-4)

| Check | rs-p05 | c40 |
| --- | ---: | ---: |
| Stateless FP32 vs PyTorch | 5/5, max 2.34e-5 | 5/5, max 3.89e-5 |
| KV v4 check (eager / traced, fp32kv) | 3.05e-5 / 3.05e-5 | 2.17e-5 / 2.17e-5 |
| KV v4 fp32kv source vs PyTorch | max 3.81e-5, 0 rows outside | max 2.57e-5, 0 rows |
| INT8 KV v4 vs stateless INT8 | max 2.00e-5, 0 rows outside | max 1.69e-5 |

`int8-merged` is 22.7 MB and the compiled `TinyChineseV2KVBatchV4FP32KVINT8.mlmodelc` 22 MB, as for c40.

**Search** (INT8 vs FP32 fixture, 125 cases)

- Generation-order top 1: **125/125** (c40 121/125); common scores within 0.18; p50 66.5 ms (c40 65.9 ms).
- Displayed top 1 (INT8 top 10 rescored with FP32 LM scores at λ 1.6, judged as for c40; the same script reproduces c40's 122/125): **124/125** against the 123 gate, **pass**. The one difference is a mixed input whose INT8 pick is in the FP32 top 10, a swap of near-tied neighbours.
- Text sets identical to the fixture: 33/125 (c40 37/125).

**Latency** (Mac, same session, p50, ms)

| prompt | step | c40 | rs-p05 |
| --- | --- | ---: | ---: |
| 48 | `prompt_prefix` | 3.30 | 4.10 |
| 48 | `extend_prefix_1` | 1.43 | 1.31 |
| 48 | `scored_step_b16` | 3.68 | 3.41 |
| 48 | `score_b16` | 16.89 | 16.43 |
| 80 | `prompt_prefix` | 4.58 | 4.54 |
| 80 | `extend_prefix_1` | 1.25 | 1.24 |
| 80 | `scored_step_b16` | 3.33 | 3.72 |
| 80 | `score_b16` | 17.40 | 17.49 |

Same shape; the differences go both ways and are measurement noise.

**iOS resource**: `outputs/deployment/zh-v2-20m-rs-p05-kvbatch-v4/ios-fp32kv/`, resource name `TinyChineseV2KVBatchV4FP32KVINT8.mlmodelc` as before. It goes to Vime only after test confirmation passes and c40 is to be replaced.

## Next

1. Loop20M-v2 Phase 0d freezes the r2 colloquial and public pinyin tests; the new-word test version is built from them; preregistered test confirmation.
2. If it passes, Vime swaps the resource per the Vime part of the [c40 brief](mac-zh-v2-20m-colloq.md) and runs the fixture gate (displayed top 1 ≥ 123/125) and the iPhone 13 Pro device checks.
