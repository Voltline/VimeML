# `vimeml-zh-v3-20m` 架构演进与 Wave 1–6 训练记录

2026-12-29 整理。英文译本见 [docs/zh/training/training-zh-v3-20m-plan.md](../../../zh/training/training-zh-v3-20m-plan.md)。

## 目标与约束

- 沿用 `zh13` 12,288 词表（SHA256 `68bd37c4…7e5a`）、`context_length = 128`、绑定词嵌入/输出头及全部训练语料，围绕移动端 `INT8 block-32` 量化与单模型内存/时延预算重构 20M 架构（`tiny_gpt_zh_v3`）。
- 全程只使用 `development` 集合筛选架构；不引入 4-bit 量化（此前 `INT4 b32` 与 4-bit 调色板在长句 argmax 下误差偏大）；最终保留 `CONT_ID = 37` 与单分支音节共识滑窗解码。

## Wave 1–6 筛选收敛路径

- **Wave 1–2（积木正交消融与组合，50% Stage 1 + 45K 蒸馏）**：验证融合 QKV/FFN、`RoPE` + 分头 `QK-norm`、跨层 KV 共享、`ShortConv`、`qkv_conv` 与训练期双步辅助头 `MTP`（导出时剥离，零推理开销）。淘汰 `d_emb = 192`、`dual_exit`、`logit_softcap = 30.0`。
- **Wave 3（16L / 12L 混合骨架全量双种子 + 真机验收）**：推荐候选 `fast12_hyb_s2`（4 ShortConv + 8 MQA）显著降低内存（`38.35 MiB`, `−36.1%`），但真机端到端 `p50` 较 `v2` 略慢 `+2.6 ms`（`73.6` vs `71.0 ms`）。
- **Wave 5（算子归因与剪枝）**：同构对照证实 `ShortConv` 滚动状态是真机延迟大头，而 `RoPE + QK-norm` 仅增加 `+0.32 ms`（`p50`）却提升 240 题 Top-1 `+3` 题；同时门控重排 `s7_b12_g4` 稳定跳过约 `12%–13.5%` 重排并降延迟 `4.0–6.5 ms`。
- **Wave 6（纯融合 MQA + RoPE + QK-norm 容量回调，15.7M–18.7M）**：锁定 `0` 层 `ShortConv`、无 `qkv_conv`、fused QKV/FFN、`RoPE + QK-norm` 与 `n_kv_heads = 1, head_dim = 64`。

## 胜出架构：`w6_m9_d384_s2`

| 项目 | 参数 |
| --- | --- |
| 架构标识符 | `tiny_gpt_zh_v3` (`vimeml-zh-v3-20m`) |
| 层数 / 宽度 / 头数 | 9 层，`d_model = d_emb = 384`，`Q = 6 / KV = 1`（6:1 MQA），`head_dim = 64`，SwiGLU `d_ff = 960` |
| 位置与归一化 | `RoPE`（`theta = 10000`）+ 分头 `QK-norm` + Pre-RMSNorm（`eps = 1e-5`），无 bias，无 `ShortConv`，无 `qkv_conv` |
| 部署参数量 / KV 层数 | `17,776,896` / `9`（较 `v2` 9L × 6 KV 头的缓存缩小至 `1/6`） |
| 词表与上下文 | SentencePiece unigram `12,288`（`68bd37c4…7e5a`），`context = 128`，`CTX=4, READ=5, OUT=6, CONT=37` |
| 训练配方（`s2`） | Stage 1 底座（`844,730` 步，`zh13-12k-fresh-s2-c128`）→ `200M` 教师 KD（`90,000` 步）→ `colloq-c40`（`30,000` 步）→ `rs-p05`（`10,000` 步）→ `inc-kl`（`4,000` 步，`seed = 20261222`） |
| 最终权重 SHA256 | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |

## Wave 6 开发集对比（仅 `development`）

全量生成（`beam = 16, topk = 10, λ = 1.6`）与在线滑窗（`4,552` 条 `ime-pinyin-zh-colloq-v1` dev，配对基准 `inc-kl-r2`）：

| 候选 | 口语 λ1.6 (`λ0`) | 公开 λ1.6 (`f/m/i`) | 新词 `B / A / o` | Standard | 在线 `cons_s7` Top-1 (`Flip ≥1c`) | 在线 `s7_b12_g4` Top-1 (`Flip ≥1c`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inc-kl-r2`（现网 `v2`） | `42.53` (`38.36`) | `56.50` (`86.5/55.6/29.9`) | `31.38 / 4.48 / 28.72` | `93.68` | `40.38` (`24.24%`) | — |
| `w6_m10_d320_s1-inc` | `42.86` (`38.55`) | `55.81` (`86.8/54.6/29.6`) | `30.46 / 4.25 / 29.53` | `93.68` | `40.75` (`24.25%`) | `40.00` (`25.35%`) |
| `w6_m8_d384_s1-inc` | `42.64` (`37.65`) | `55.02` (`87.5/53.5/28.4`) | `28.28 / 4.71 / 28.72` | `92.72` | `40.69` (`24.36%`) | `39.52` (`25.30%`) |
| `w6_m9_d384_s1-inc` | `41.98` (`38.09`) | `56.74` (`87.0/55.7/30.4`) | `28.39 / 4.02 / 29.19` | `94.37` | `40.36` (`23.82%`) | `39.63` (`25.00%`) |
| **`w6_m9_d384_s2-inc`** | **`42.51` (`38.86`)** | **`56.21` (`86.3/54.9/31.1`)** | **`29.43 / 3.45 / 29.77`** | **`93.75`** | **`40.55` (`24.17%`)** | **`39.72` (`25.05%`)** |

单 BOS 联想格式（`single_bos_nl`）上 `w6_m9_d384_s2-inc` 为 `A1 = 14.92%`、`C_init = 55.0%`。配置见 `configs/zh/v3_w6/`，模型实现见 `src/vimeml/training/model_zh_v3.py`，部署打包与 Core ML 转换见 `src/vimeml/deployment/zh_v3_coreml.py` 与 `scripts/zh/deployment/coreml_zh_v3.py`。
