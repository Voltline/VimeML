# vimeml-zh-v2-20m 候选 rs-p05：Core ML 构建与对齐（Mac）

`rs-p05` 是[新词复用增强计划](../training/training-zh-newword-reuse-plan.md)的胜出臂：在 `colloq-c40` 上续训 10,000 次更新，development 上通过了守门条件 1–4。test 确认还要等 Loop20M-v2 Phase 0d 冻结 r2 test，本文先做 Mac Core ML 对齐，相对计划第 6 节第 3 条的顺序（先 test 确认后 Mac 对齐）提前，记为计划偏离。线上仍是 `colloq-c40`，本次不交给 Vime。

结构、tokenizer、prompt 格式和解码约定与 `colloq-c40` 完全相同。所以流程就是 [c40 任务说明](mac-zh-v2-20m-colloq.md)换权重重跑一遍：配方、变体、搜索和门槛都不变。

## 模型与交接包

| 项 | 值 |
| --- | --- |
| 源 checkpoint | `artifacts/models/tiny-zh13-12k-pinyin-rs-p05/final.pt`，第 10,000 步，SHA256 `31f52f2b…8cbc` |
| 推理包 | `artifacts/releases/vimeml-zh-v2-20m-rs-p05/inference/`（`deployment.pt` SHA256 `6c3ea742…1801`） |
| FP32 fixture | `outputs/deployment/vimeml-zh-v2-20m-rs-p05-fp32-input/` |
| 生成 fixture | `outputs/vime-fixtures/zh-generation-v2-20m-rs-p05-task-r1/`（同 c40 的 125 例，`prompt_ids` 完全相同；重排后 top 1 有 20 例与 c40 不同） |
| 交接 ZIP | `zh-v2-20m-rs-p05-handoff-20261208.zip`，104,972,448 字节，SHA256 `93fa02b3…bc85`，11 个文件，Mac 上 `SHA256SUMS` 全部通过 |

`scripts/zh/deployment/prepare_zh_v2_20m.py --model rs-p05` 可以重建 ZIP 中的每个文件。

## Mac 结果（2026-12-08）

**对齐**（门槛 3e-4）

| 检查 | rs-p05 | c40 |
| --- | ---: | ---: |
| 无状态 FP32 对 PyTorch | 5/5，最大 2.34e-5 | 5/5，最大 3.89e-5 |
| KV v4 检查（eager / traced，fp32kv） | 3.05e-5 / 3.05e-5 | 2.17e-5 / 2.17e-5 |
| KV v4 fp32kv 源包对 PyTorch | 最大 3.81e-5，容差外 0 行 | 最大 2.57e-5，0 行 |
| INT8 KV v4 对无状态 INT8 | 最大 2.00e-5，容差外 0 行 | 最大 1.69e-5 |

`int8-merged` 22.7 MB，编译后的 `TinyChineseV2KVBatchV4FP32KVINT8.mlmodelc` 22 MB，与 c40 相同。

**搜索**（INT8 对 FP32 fixture，125 例）

- 生成顺序 top 1：**125/125**（c40 为 121/125）；共同分数差最多 0.18；p50 66.5 ms（c40 65.9 ms）。
- 显示顺序 top 1（INT8 前 10 用 FP32 LM 分数以 λ 1.6 重排，与 c40 的判定方式相同，同一脚本对 c40 复现出 122/125）：**124/125**，门槛 123，**通过**。唯一的差异是一例混拼输入，INT8 选中的候选在 FP32 前 10 中，是近乎并列的邻位交换。
- 文本集合与 fixture 完全相同的有 33/125（c40 为 37/125）。

**延迟**（Mac，同一会话，p50，ms）

| prompt | 步骤 | c40 | rs-p05 |
| --- | --- | ---: | ---: |
| 48 | `prompt_prefix` | 3.30 | 4.10 |
| 48 | `extend_prefix_1` | 1.43 | 1.31 |
| 48 | `scored_step_b16` | 3.68 | 3.41 |
| 48 | `score_b16` | 16.89 | 16.43 |
| 80 | `prompt_prefix` | 4.58 | 4.54 |
| 80 | `extend_prefix_1` | 1.25 | 1.24 |
| 80 | `scored_step_b16` | 3.33 | 3.72 |
| 80 | `score_b16` | 17.40 | 17.49 |

结构相同，差异在两个方向上都有，属于测量噪声。

**iOS 资源**：`outputs/deployment/zh-v2-20m-rs-p05-kvbatch-v4/ios-fp32kv/`，资源名沿用 `TinyChineseV2KVBatchV4FP32KVINT8.mlmodelc`。在 test 确认通过、决定替换 c40 之前，不交给 Vime。

## 下一步

1. Loop20M-v2 Phase 0d 冻结 r2 口语与公开拼音 test，从中构建新词集 test 版，做预注册的 test 确认。
2. 通过后，Vime 按 [c40 任务说明](mac-zh-v2-20m-colloq.md)的 Vime 部分替换资源，跑 fixture 门槛（显示 top 1 ≥ 123/125）和 iPhone 13 Pro 真机检查。
