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

**iOS resource**: `outputs/deployment/zh-v2-20m-rs-p05-kvbatch-v4/ios-fp32kv/`, resource name `TinyChineseV2KVBatchV4FP32KVINT8.mlmodelc` as before. Vime has tested it on a branch (below); it is not merged or shipped before test confirmation passes.

## Next

1. Loop20M-v2 Phase 0d freezes the r2 colloquial and public pinyin tests; the new-word test version is built from them; preregistered test confirmation.
2. If it passes, Vime swaps the resource per the Vime part of the [c40 brief](mac-zh-v2-20m-colloq.md) and runs the fixture gate (displayed top 1 ≥ 123/125) and the iPhone 13 Pro device checks.

## Vime integration test (2026-12-08)

On a Vime branch, rs-p05 replaced c40's four files in place (model, manifest, KV fixture, generation fixture) with no code change. The branch is not pushed and is merged only after test confirmation passes.

**Fixture gate** (simulator, INT8 vs FP32 fixture, 125 cases)

| Item | Result | Gate |
| --- | ---: | ---: |
| `prompt_ids` identical | 125/125 | 125 |
| Displayed top 1 | 123/125 (124 on the Mac) | ≥ 123, pass |
| Final score difference | at most 0.567 | about 0.6 |

- The two displayed top 1 differences are mixed inputs, swaps of near-tied neighbours: `zh-pin-cped-c68c09b368/mixed`, `zh-pin-risawoz-a2eeb241ef/mixed`.
- 28 cases have different text sets, all at ranks 7–10; only `zh-pin-risawoz-85008309ed/initials` sits 0.73 above the tenth score, the rest within 0.31. This is the same kind as c40 (14 cases differing above rank 10 on the Mac) and v1's released INT8 package (86/125 identical sets): INT8 beam paths on long abbreviated input, with alignment passing at about 2e-5. Recorded as a note, not a failure.

**Devices** (one Release build, c40 and rs-p05 alternating, two rounds each)

| Metric | 13 Pro c40 | 13 Pro rs-p05 | 16 Pro Max c40 | 16 Pro Max rs-p05 |
| --- | --- | --- | --- | --- |
| Rime rerank p50 / p95 (ms) | 4.1 / 8.0, 4.0 / 7.5 | 4.1 / 7.6, 4.0 / 7.5 | 2.8 / 5.0 | 2.7 / 4.8 |
| Keys within 60 ms | 100% | 100% | 100% | 100% |
| Cold load, rerank / generation (ms) | 982 / 448, 835 / 409 | 950 / 414, 827 / 400 | 991 / 351, 597 / 339 | 591 / 303, 591 / 303 |
| Peak memory (MB) | 82.4, 82.5 | 84.9, 83.5 | 91.9, 85.1 | 84.3, 85.0 |
| Per-key generation p50 / p95 (ms) | 54.5 / 136.6, 52.0 / 136.5 | 52.3 / 136.3, 52.3 / 136.8 | 34.0 / 94.7, 34.5 / 87.4 | 34.2 / 90.2, 32.9 / 86.7 |
| One-shot generation p50 / p95 (ms) | 92.9 / 157.2, 91.0 / 155.6 | 91.3 / 156.4, 91.7 / 156.8 | 59.8 / 103.4, 56.7 / 98.1 | 57.3 / 98.5, 57.4 / 97.8 |

The differences lie within round-to-round variation; the slower first-round cold loads are a first-load cache effect on both sides. Rerank stays within 60 ms on every key on both phones. Per-key generation is within 60 ms for about 56% of keys on the 13 Pro, as for c40; whole-sentence generation stays behind its development switch. The weights in each build were checked against their model.

The only remaining condition is the [test confirmation](../benchmarks/confirmation-zh-newword-reuse-plan.md): if it passes, the Vime branch is merged and shipped; if not, the branch is dropped.
