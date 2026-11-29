# zh-800m arch2 1-D varlen speed path (2026-11-29)

Execution optimizations for the [arch2 training plan](../../training/training-zh-800m-arch2-plan.md), keeping the model shape (`776,524,928` parameters), data mixture (`zh800m-12k-c512`, `985aecea…`), pinyin stores (`zh-pinyin-pt-12k`, `562e0340…`), optimizer, loss weights and BF16 matmul precision (no FP8) unchanged. The formal evaluation and released `vimeml-zh-v2-800m` checkpoint (`final.pt`, SHA256 `8af7dab5…d58b`) ran on the pre-speedup code ([arch2 evaluation](../zh-800m-arch2-eval-20261123/report.md)); this change brings subsequent runs within the plan's 1.5-day (`36 h`) target while producing compatible checkpoints.

The Chinese version is at [docs/zh-CN/zh/reports/zh-800m-arch2-speed-20261129/report.md](../../../zh-CN/zh/reports/zh-800m-arch2-speed-20261129/report.md).

## Speed progression (8 ranks, k = 4, 299,741 updates)

Measured in the same 8-rank data-parallel setup:

| Configuration | Rank sharing & bucketing | Execution path | Mean update | Pure training time (299,741 updates) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `configs/zh/train-zh800m-arch2-k4.toml` | Contiguous rank slice, `bucket_multiplier = 16` | 2-D `[B, 2048]` packing, `flex_attention` | 0.770 s | 230,916 s (64.1 h) | Full run measured |
| `k4-stride` (`8d07317` + `bm = 64`) | Strided rank slice, `bucket_multiplier = 64` | 2-D `[B, 2048]` packing, `flex_attention` | 0.581 s | 174,175 s (48.4 h) | Full run measured |
| `configs/zh/train-zh800m-arch2-k4-varlen.toml` | Strided rank slice, `bucket_multiplier = 64` | 1-D varlen + custom Triton kernels + `VIMEML_STAGE_DIR` | 0.301 s | 9,020 s measured (29,975 updates); 90,196 s (25.1 h) projected | Two-milestone verification (10%) |

Note on the projection: over the first `29,975` updates (to milestone 2), rank 0 recorded `training_seconds = 9,019.8 s` (`0.301 s` / update, remaining `training_only_eta_seconds = 81,175.9 s`), `log_every = 25` sampled step timings averaged `0.293 s` / update (`1,199` samples), and ranks `1–7` step loops totaled `9,954–9,957 s`. Extrapolating rank 0's `0.301 s` / update over all `299,741` updates gives `90,196 s` (`25.1 h`) of pure updates, or about `26.0 h` including 20 FP32 milestone validations (`~146.6 s` each, ~`0.8 h`) and the one-time `417.2 s` compilation warmup, assuming later length pools and host I/O maintain similar per-update rates. This is below the plan's `≤ 0.43 s` / update (`≤ 36 h`) target at `k = 4`.

Across `29,975` updates of the 1-D varlen run, totals match the unfused schedule: `245,555,200` LM examples, `9,431,863,038` LM input/supervised tokens, `46,041,600` pinyin examples (`314,495,083` supervised pinyin tokens across the four kinds), and `11,083,407,360` padded positions.

## Code changes

Implemented in `src/vimeml/training/arch2_varlen.py`, integrated into `src/vimeml/training/joint_zh200m.py` behind `[runtime] fast_varlen = true`, with supporting host I/O updates in `src/vimeml/tokenizer/store.py`, `src/vimeml/training/data.py`, `src/vimeml/training/data_mixture.py`, `src/vimeml/training/joint_zh_pinyin.py` and `scripts/zh/training/train_zh200m.py`:

1. **1-D varlen packing and static token buckets.** Each rank concatenates its LM windows (`Worker1DLMCollator`) and pinyin samples (`Sharded1DPinyinDataset`) into flat 1-D sequences (`split_and_pad_1d_passes`), removing 2-D `[B, 2048]` row padding and per-step `flex_attention` block-mask construction. Sequences split across microbatch passes up to `max_pass_tokens = 81,920` and pad to `36` static bucket sizes (`2,048..65,536` step `2,048`; `69,632..81,920` step `4,096`). `prewarm_varlen_buckets` compiles all `36` bucket shapes once before DDP wrapping (`417.2 s` warmup); `compiled_graphs` stayed at `36` with zero recompiles across all `29,975` updates and two FP32 validations.
2. **Custom Triton operators and fused projections.** `FusedArch2Decoder` merges `query`/`key`/`value` into `qkv_proj` and `gate`/`up` into `gate_up_proj`, preserving parameter count (`776,524,928`), BF16 matmuls and FP32 residual streams. Four registered autograd custom ops (`triton_varlen_gqa_op`, `qk_rmsnorm_rope_op`, `rmsnorm_bf16_op`, `swiglu_gate_up_op`) execute forward and backward without `torch.compile` graph breaks on dynamic `cu_seqlens` and tile tables.
3. **Worker assembly, optional local read staging and sync reduction.** `TokenStore.read_array` returns zero-copy `uint16` NumPy views (`SentenceWindowDataset.fast_arrays`); `resolve_read_path` redirects read-only stores, maps and indexes to `VIMEML_STAGE_DIR` (verified in parallel via `verify_digests`) when present; `RankShardedPrefetchBatchSampler` prefetches bucketed LM index lists asynchronously. Weighted cross-entropy and per-task loss sums accumulate on device without per-microbatch `.item()` host syncs, DDP overlaps gradient all-reduce on the final pass (`bucket_cap_mb = 128`, `gradient_as_bucket_view = True`), and each update runs two small collectives (`counts` before forward, reduced losses after `optimizer.step()`).
4. **Standard checkpoint compatibility.** `checkpoint_payload` and `restore_checkpoint` bidirectionally convert model parameters (`to_unfused_state_dict` / `load_from_unfused_state_dict`) and `AdamW` moments (`unfuse_optimizer_state_dict` / `fuse_optimizer_state_dict`). Checkpoints keep format `vimeml_tiny_gpt_zh800m_arch2` and load with `strict=True` into unmodified `TinyGPTZh800mArch2` for evaluation, desktop inference and distillation.
5. **Lifecycle utilities.** `train_zh200m.py` adds `--stop-after-milestone K` to halt cleanly after milestone `K` while preserving the full `max_steps` LR schedule, and `run` calls `torch.cuda.empty_cache()` around validations so validation buffers do not fragment training allocations.

Unit tests in `tests/test_arch2_varlen.py` cover eager/packed/KV-cache equivalence with `Arch2Decoder`, step-0 and multi-step `AdamW` checkpoint roundtrips, `build_varlen_tiles_from_lens_cpu` / `split_and_pad_1d_passes`, `VIMEML_STAGE_DIR` fallback, and `configs/zh/train-zh800m-arch2-k4-varlen.toml` contract validation.

## Two-milestone convergence & reload verification

Run with `configs/zh/train-zh800m-arch2-k4-varlen.toml --stop-after-milestone 2` against the unfused `k4-stride` (`bucket_multiplier = 64`) full run at identical token counts (`4,719,015,957` supervised LM tokens at milestone 1, step `14,988`; `9,431,863,038` at milestone 2, step `29,975`), in FP32:

| Milestone | Metric | Unfused (`k4-stride`) | 1-D varlen (`k4-varlen`) | Diff (`varlen − unfused`) |
| --- | --- | ---: | ---: | ---: |
| **1** (14,988 / 4.72B tok) | `web` BPC / loss | 3.7187 / 3.5506 | 3.7198 / 3.5516 | +0.0011 BPC |
|  | `chat` BPC / loss | 5.4280 / 4.4320 | 5.4256 / 4.4300 | −0.0024 BPC |
|  | `probe` BPC / loss | 3.7085 / 3.5398 | 3.7092 / 3.5406 | +0.0008 BPC |
| **2** (29,975 / 9.43B tok) | `web` BPC / loss | 3.6173 / 3.4538 | 3.6160 / 3.4525 | −0.0013 BPC |
|  | `chat` BPC / loss | 5.3394 / 4.3596 | 5.3402 / 4.3603 | +0.0008 BPC |
|  | `probe` BPC / loss | 3.6063 / 3.4424 | 3.6051 / 3.4412 | −0.0012 BPC |

Pinyin validation at the same two milestones (`tf_exact / loss`, FP32):

| Milestone | Pinyin kind | Unfused (`k4-stride`) | 1-D varlen (`k4-varlen`) |
| --- | --- | ---: | ---: |
| **1** (14,988) | `full` / `mixed` | 0.720 / 0.222 · 0.423 / 0.629 | 0.723 / 0.224 · 0.413 / 0.629 |
|  | `initials` / `error` | 0.230 / 1.143 · 0.572 / 0.408 | 0.229 / 1.148 · 0.551 / 0.419 |
| **2** (29,975) | `full` / `mixed` | 0.749 / 0.193 · 0.437 / 0.582 | 0.747 / 0.200 · 0.447 / 0.585 |
|  | `initials` / `error` | 0.250 / 1.084 · 0.593 / 0.370 | 0.246 / 1.088 · 0.578 / 0.384 |

For the `k4-stride` baseline full run (`299,741` updates), milestone 20 FP32 BPC was `3.1929` web, `5.1007` chat, `3.1871` probe, matching the released `k4` run (`3.1861` web, `5.1010` chat, `3.1809` probe) within run-to-run variation.

Post-run reload audit on `milestone-01.pt`, `milestone-02.pt` and `last.pt`: all three loaded with `strict=True` into unfused `TinyGPTZh800mArch2` and `optimizer_for`, and produced finite logits (`[2, 32, 12288]`).

## Pass budget & configuration notes

- Without activation checkpointing, `max_pass_tokens = 81,920` is the verified zero-recomputation pass budget; raising `max_pass_tokens` to `114,688` without activation checkpointing ran out of memory on dense single-pass updates (~98K tokens/rank).
- `configs/zh/train-zh800m-arch2-k4.toml` stays unchanged as the frozen configuration of the `2026-11-23` released checkpoint (`final.pt` `8af7dab5…d58b`). Use `configs/zh/train-zh800m-arch2-k4-varlen.toml` for the 1-D varlen execution path.
