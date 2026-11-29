# zh-800m arch2 1-D 变长训练提速报告（2026-11-29）

本报告记录 [arch2 训练计划](../../training/training-zh-800m-arch2-plan.md)中推后实现的执行层提速改动，保持模型结构（`776,524,928` 参数）、混合数据（`zh800m-12k-c512`，`985aecea…`）、拼音 store（`zh-pinyin-pt-12k`，`562e0340…`）、优化器、loss 权重与 BF16 矩阵乘精度（不用 FP8）不变。此前已评测并发布的 `vimeml-zh-v2-800m`（`final.pt`，SHA256 `8af7dab5…d58b`）运行在提速前的代码上（[arch2 评测报告](../zh-800m-arch2-eval-20261123/report.md)）；本次改动把后续复训与同类规模运行的耗时压进计划设定的 1.5 天（`36 h`）目标，同时保持检查点格式与标准推理/评测代码完全兼容。

英文版：[docs/zh/reports/zh-800m-arch2-speed-20261129/report.md](../../../../zh/reports/zh-800m-arch2-speed-20261129/report.md)。

## 提速演进（8 进程、k = 4、299,741 次更新）

均在同一套 8 进程数据并行设置下测得：

| 配置 | 分卡与分桶 | 执行路径 | 平均单步 | 纯训练耗时（299,741 步） | 状态 |
| --- | --- | --- | ---: | ---: | --- |
| `configs/zh/train-zh800m-arch2-k4.toml` | 连续切分、`bucket_multiplier = 16` | 二维 `[B, 2048]` 打包、`flex_attention` | 0.770 s | 230,916 s（64.1 h） | 完整跑完实测 |
| `k4-stride`（`8d07317` + `bm = 64`） | 跨步均分、`bucket_multiplier = 64` | 二维 `[B, 2048]` 打包、`flex_attention` | 0.581 s | 174,175 s（48.4 h） | 完整跑完实测 |
| `configs/zh/train-zh800m-arch2-k4-varlen.toml` | 跨步均分、`bucket_multiplier = 64` | 一维变长 + Triton 融合算子 + `VIMEML_STAGE_DIR` | 0.301 s | 9,020 s 实测（前 29,975 步）；90,196 s（25.1 h）推算 | 两里程碑验证（10%） |

全长耗时推算口径说明：前 `29,975` 步（至第 2 测点）中，rank 0 记录 `training_seconds = 9,019.8 s`（均值 `0.301 s`/步，剩余 ETA `training_only_eta_seconds = 81,175.9 s`），`log_every = 25` 采样步耗时均值为 `0.293 s`/步（`1,199` 条日志），ranks `1–7` 的步循环耗时为 `9,954–9,957 s`。按 rank 0 均速 `0.301 s`/步外推 `299,741` 步，纯更新约 `90,196 s`（`25.1 h`），计入 20 次全量 FP32 验证（每次约 `146.6 s`，共约 `0.8 h`）及一次性 `417.2 s` 编译预热后约 `26.0 h`；该推算假设后续长度池与主机 I/O 速率保持平稳。当前 `0.301 s`/步已满足计划在 k = 4 下 ≤ `0.43 s`/步（≤ `36 h`）的目标。

前 `29,975` 步的总计与未融合基线逐项对齐：LM 样本 `245,555,200`、LM 输入与监督 token `9,431,863,038`、四类拼音样本共 `46,041,600`（监督 token `314,495,083`）、填充位置总计 `11,083,407,360`。

## 代码改动内容

核心实现位于 `src/vimeml/training/arch2_varlen.py`，通过 `[runtime] fast_varlen = true` 接入 `src/vimeml/training/joint_zh200m.py`，并在 `src/vimeml/tokenizer/store.py`、`src/vimeml/training/data.py`、`src/vimeml/training/data_mixture.py`、`src/vimeml/training/joint_zh_pinyin.py` 及 `scripts/zh/training/train_zh200m.py` 中配合主机 I/O 与生命周期改进：

1. **一维变长拼接与静态 token 分桶**：每个进程把 LM 窗口（`Worker1DLMCollator`）和拼音样本（`Sharded1DPinyinDataset`）拼接为一维扁平序列（`split_and_pad_1d_passes`），取消二维 `[B, 2048]` 行内打包与每步构造 `flex_attention` 块掩码的开销。序列按 `max_pass_tokens = 81,920` 拆分微批 pass，并填充到 `36` 个固定长度桶（`2,048..65,536` 步长 `2,048`；`69,632..81,920` 步长 `4,096`）。DDP 封装前通过 `prewarm_varlen_buckets` 对 `36` 个桶一次性完成预热编译（耗时 `417.2 s`），之后整个 `29,975` 步与两次 FP32 验证期间 `compiled_graphs = 36` 无重编译。
2. **自定义 Triton 算子与投影融合**：`FusedArch2Decoder` 将 `query`/`key`/`value` 合并为 `qkv_proj`，将 `gate`/`up` 合并为 `gate_up_proj`，参数量保持 `776,524,928` 不变，残差路径保持 FP32、矩阵乘保持 BF16。四个注册的 autograd 自定义算子（`triton_varlen_gqa_op`、`qk_rmsnorm_rope_op`、`rmsnorm_bf16_op`、`swiglu_gate_up_op`）使动态 `cu_seqlens` 与 tile 元数据不触发 `torch.compile` 图断点。
3. **Worker 侧整理、可选本地读取暂存与去同步**：`TokenStore.read_array` 返回零拷贝 `uint16` NumPy 视图（`SentenceWindowDataset.fast_arrays`）；`resolve_read_path` 在设置 `VIMEML_STAGE_DIR` 时将只读数据、映射与索引重定向到指定本地暂存目录（由多线程 `verify_digests` 并行核对 SHA-256）；`RankShardedPrefetchBatchSampler` 异步预取分桶后的 LM 索引批次。加权交叉熵与各任务 loss 求和在设备端以 FP32 累积，去掉微批 `.item()` 主机同步；仅在最后一个 pass 触发 DDP 通信重叠（`bucket_cap_mb = 128`、`gradient_as_bucket_view = True`），每次更新仅保留两次小张量通信（前向前的 token 计数与 `optimizer.step()` 后的 loss 归约）。
4. **标准检查点双向兼容**：`checkpoint_payload` 与 `restore_checkpoint` 在保存和恢复时自动在融合权重/优化器状态与未融合结构之间双向转换（`to_unfused_state_dict` / `load_from_unfused_state_dict`、`unfuse_optimizer_state_dict` / `fuse_optimizer_state_dict`）。落盘文件保持 `vimeml_tiny_gpt_zh800m_arch2` 格式，可由未修改的 `TinyGPTZh800mArch2` 以 `strict=True` 直接加载用于评测、桌面推理和蒸馏。
5. **运行生命周期辅助**：`train_zh200m.py` 新增 `--stop-after-milestone K`，支持按完整 `max_steps` 学习率曲线跑到第 `K` 个测点后干净退出；`run` 在验证前后调用 `torch.cuda.empty_cache()`，避免 FP32 验证缓冲碎片影响训练分配。

单元测试 `tests/test_arch2_varlen.py` 覆盖与标准 `Arch2Decoder` 的 eager/打包/KV cache 前向及反向一致性、step 0 及多步 `AdamW` 检查点双向转换、一维 pass 切分与静态桶构建、`VIMEML_STAGE_DIR` 回退及 `configs/zh/train-zh800m-arch2-k4-varlen.toml` 的 `build_plan` 契约。

## 两里程碑收敛性与检查点兼容性验证

使用 `configs/zh/train-zh800m-arch2-k4-varlen.toml --stop-after-milestone 2` 跑至第 2 测点，与未融合的 `k4-stride`（`bucket_multiplier = 64`）完整运行在完全相同的监督词元数（测点 1 为 `4,719,015,957` 步 `14,988`；测点 2 为 `9,431,863,038` 步 `29,975`）对比 FP32 验证结果：

| 测点 | 指标 | 未融合（`k4-stride`） | 一维变长（`k4-varlen`） | 差值（`varlen − unfused`） |
| --- | --- | ---: | ---: | ---: |
| **1**（14,988 / 4.72B tok） | `web` BPC / loss | 3.7187 / 3.5506 | 3.7198 / 3.5516 | +0.0011 BPC |
|  | `chat` BPC / loss | 5.4280 / 4.4320 | 5.4256 / 4.4300 | −0.0024 BPC |
|  | `probe` BPC / loss | 3.7085 / 3.5398 | 3.7092 / 3.5406 | +0.0008 BPC |
| **2**（29,975 / 9.43B tok） | `web` BPC / loss | 3.6173 / 3.4538 | 3.6160 / 3.4525 | −0.0013 BPC |
|  | `chat` BPC / loss | 5.3394 / 4.3596 | 5.3402 / 4.3603 | +0.0008 BPC |
|  | `probe` BPC / loss | 3.6063 / 3.4424 | 3.6051 / 3.4412 | −0.0012 BPC |

同期四类拼音 teacher-forcing 验证（`tf_exact / loss`，FP32）：

| 测点 | 拼音类型 | 未融合（`k4-stride`） | 一维变长（`k4-varlen`） |
| --- | --- | ---: | ---: |
| **1**（14,988） | `full` / `mixed` | 0.720 / 0.222 · 0.423 / 0.629 | 0.723 / 0.224 · 0.413 / 0.629 |
|  | `initials` / `error` | 0.230 / 1.143 · 0.572 / 0.408 | 0.229 / 1.148 · 0.551 / 0.419 |
| **2**（29,975） | `full` / `mixed` | 0.749 / 0.193 · 0.437 / 0.582 | 0.747 / 0.200 · 0.447 / 0.585 |
|  | `initials` / `error` | 0.250 / 1.084 · 0.593 / 0.370 | 0.246 / 1.088 · 0.578 / 0.384 |

`k4-stride` 完整运行（`299,741` 步）在第 20 测点的 FP32 BPC 为 `3.1929`（web）、`5.1007`（chat）、`3.1871`（probe），与已发布的 `k4` 运行（`3.1861` / `5.1010` / `3.1809`）处于同级运行波动内。

检查点重加载审计：`milestone-01.pt`、`milestone-02.pt` 与 `last.pt` 全部以 `strict=True` 通过标准未融合 `TinyGPTZh800mArch2` 与 `optimizer_for` 加载，前向输出 logits（`[2, 32, 12288]`）全有限。

## 分桶上限与配置约定

- 在不开启激活重计算（activation checkpointing）时，`max_pass_tokens = 81,920` 是已验证的零重计算上限；未开重计算而将 `max_pass_tokens` 提至 `114,688` 会在单 pass 稠密步（约 98K token/进程）超出内存上限。
- `configs/zh/train-zh800m-arch2-k4.toml` 保持冻结不变，作为 `2026-11-23` 已发布检查点（`final.pt` `8af7dab5…d58b`）的对应配置；一维变长提速路径对应配置文件为 `configs/zh/train-zh800m-arch2-k4-varlen.toml`。
