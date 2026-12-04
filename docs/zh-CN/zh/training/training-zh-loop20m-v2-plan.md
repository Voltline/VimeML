# 下一代 `Loop-20M`（`Loop20M-v2`）模型架构设计与研发计划

2026-12-04 起草，训练前提交。本文是参考文本，英文版见 [docs/zh/training/training-zh-loop20m-v2-plan.md](../../../zh/training/training-zh-loop20m-v2-plan.md)。

> [!IMPORTANT]
> **研发与评估纪律**：全流程严格区分研发验证集（`development`）与盲测保留集，模型选型、超参搜索与难例挖掘严禁触碰任何保留盲测集；端侧最终准入须同时通过数值对齐门禁、口语端到端候选融合门禁以及旧机型（iPhone 13 Pro）内存/延迟红线。

---

## 1. 背景与一代实测诊断（Why `Loop20M-v2`）

结合第一批 `loop20m` 五个代表臂（`a0`–`a7`，见[一代八臂消融报告](../reports/loop20m-ablation-20261130/record.md)）的[Core ML 与双真机实测](../reports/mac-20261130/zh-loop20m-coreml.md)以及 1548 题口语研发集离线拆账，现阶段的收益与短板已基本明确：

### 1.1 已验证成立的技术支点
1. **Core ML 循环权重完全去重**：`a2` / `a4` / `a7` 编译后 `.mlmodelc` 权重稳定在 `21.66–21.89 MiB`（总包 `24.3–24.9 MiB`），证明权重共享循环层在 Apple `mlprogram` INT8 对称分块量化（`block_size=32`）下不会发生权重展开复制。
2. **Step-wise LoRA 优于严格共享且量化友好**：`a4_adj_lora`（rank-16 LoRA）不仅精度全面高于无 LoRA 的 `a2_cycle_strict`，其 INT8 KV 对齐误差（`max_abs = 1.81e-5`）也低于部分无循环对照模型。
3. **与现网 `v2-20m-c40` 具备明确异构互补性**：尚未做口语微调的一代基座与 `v2-c40` 线性融合后，研发集全拼 Top-3 升至 `88.24%`（`+1.55%`）、简拼升至 `28.42% / 40.96%`。

### 1.2 一代暴露的三大核心瓶颈
1. **端侧物理瓶颈（全塔循环导致旧机型内存越界与精排偏慢）**：
   - `a4_adj_lora` 与 `a7_cycle_kvshare` 采用 `1 + 8×2 + 1 = 18` 有效层（`d=384, KV=2`），在 iPhone 13 Pro 上三函数加载后常驻/峰值 `phys_footprint` 升至 **`91.1–107.3 MiB`**（较 `v2_c40` / `a0` / `a1` 的 `82–85 MiB` 高出 `+22 MiB`，逼近 iOS 键盘扩展内存红线），冷加载达 `1.6–2.0 s`，`score_b16` 达 `34.6–36.5 ms`（慢 ~58%）。
   - `a7` 的跨轮 KV 共享（`share_loop_kv`）在 Core ML CPU 后端未降低物理内存峰值，反而因图调度开销拉高了延迟。
   - 反观窄深单 KV 头的 `a1_deep_l18`（`d=320, KV=1`），13 Pro 峰值内存仅 `85.0 MiB`，`score_b16` 仅 `25.5 ms`。
2. **目标函数瓶颈（82% 错题为池内排序错误 `RankErr`）**：
   - 全拼 `Rime ∪ Gen` Top-16 候选池召回已达 **`95.35%`**，搜索剪枝错误仅占 **`1.0%`**，但大量中等长度同音短语（合成示例：“计时十分钟” vs “即使十分钟”）因缺乏序列级判别间隔训练，正负候选分差不足或被高频先验词反超。
3. **分词器与领域分布瓶颈**：
   - 存在显著的 **SentencePiece 少 Token 偏置**（错句 token 数少于正确句的比例接近 `2:1`，跨词边界黏连成更少子词的同音错切分压过正确的多子词搭配）；
   - 一代 `loop20m` 尚未经过口语对话多轮微调（[colloq-c40](training-zh-colloq-plan.md)）与纯声母简拼强化，单模型口语准确率（`73.77%`）仍落后于做过口语微调的 `v2-c40`（`75.45%`）。

---

## 2. `Loop20M-v2` 核心架构设计

核心设计原则：**把循环算力集中花在“中段跨词语义消歧”上，用单/双 KV 头窄缓存严控内存，并通过“双出口（Dual-Exit）”实现搜索快、精排深**。

### 2.1 中段局部循环（Middle-Only Selective Looping）+ 单向相邻 LoRA

不再将全部 8 个中间层整体循环 2 遍，而是将网络划分为三段职责明确的模块：
- **Encoder Stem（前段词法/音节对齐层）**：$`L_{\mathrm{pre}} = 3`$ 层，不循环；将输入汉字上下文与 `[READ] keys [OUT]` 拼音序列映射为对齐的音节-词素表征；
- **Latent Refinement Core（中段语义消歧核心）**：$`L_{\mathrm{loop}} = 4`$ 或 $`5`$ 层、循环 `2` 遍（Adjacent + Step-specific LoRA rank-16 + 独立 Step RMSNorm）；专门执行跨词搭配推理与同音词消歧，采用一代实测局部性最好的 **Adjacent 相邻展开**（在较宽 L2 缓存设备上命中率明显优于 Cycle）；
- **Decoder Head（末段子词投影层）**：$`L_{\mathrm{post}} = 2`$ 层，不循环 + Tied Embedding LM Head；将精炼后的语义隐状态投影回 12,288 维子词空间。

### 2.2 双出口计算图（Shared-Weight Dual-Exit：搜索 1 遍、精排 2 遍）

在端侧一次停顿生成中，`scored`（受限 Beam Search 单步扩展）要连续调用 **15–28 次**，占总耗时的 80% 以上，而我们已测出 `beam=16` 候选池召回可达 `93%+`；真正决定最终 Top-1 胜负的 `score_b16`（对统一候选池批量精排）**只调用 1 次**。

```mermaid
flowchart LR
    In["Input IDs"] --> Stem["Stem Layers (3L)"]
    Stem --> Loop1["Middle Core: Pass 1 (4L, LoRA-0)"]
    Loop1 --> ExitGate{"Inference Mode"}
    ExitGate -->|"Fast Path: prefix / scored (Beam Search)"| PostFast["Post Layers (2L) + Tied Head"]
    ExitGate -->|"Deep Path: score_b16 (Pool Reranking)"| Loop2["Middle Core: Pass 2 (4L, LoRA-1)"]
    Loop2 --> PostDeep["Post Layers (2L, Shared) + Tied Head"]
```

- **训练期**：前向同时算出 Pass-1 出口（有效深度 `3 + 4 + 2 = 9` 层）与 Pass-2 出口（有效深度 `3 + 4×2 + 2 = 13` 层），联合回传梯度，零额外参数（`Post Layers` 与 `LM Head` 完全共享）。
- **Core ML 导出期（`kvbatch-v5`）**：
  - `prefix` 与 `scored` 函数绑定 **Fast Path（9 层）**：搜索速度预期可追平甚至快于现网 9 层 `v2_c40`，13 Pro 搜索耗时目标下降约 40%，且 KV Cache 仅需 **9 层**；
  - `score` 函数绑定 **Deep Path（13–15 层）**：在无 KV Cache 持久化负担的批量打分阶段释放完整 2 遍循环的深层消歧能力，单次 `score_b16` 目标耗时在 16 Pro Max 约 `17–19 ms`、13 Pro 约 `25–27 ms`（待实机验证）。

### 2.3 候选实验臂矩阵（全部严格锁定 ~20.0M 参数量、`vocab=12288`）

放弃一代在移动端性价比不佳的 `cycle_strict`（无 LoRA）与 `share_loop_kv`（Core ML CPU 高内存峰值），聚焦以下 4 个正交实验臂：

| 实验臂代号 | 拓扑结构 `(Pre + Loop×2 + Post)` | 有效深度 (Fast / Deep) | 维度 `(d, FFN, H / KV_H, D_h)` | KV 层数 (Search) | 设计定位与验证假设 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`b0_arch2_l12`** | `12` 层无循环（对照基线） | `12 / 12` | `(320, 1152, 5/1, 64)` + SwiGLU | `12 × 1` | 窄深无循环强基线（由 `a1_deep_l18` 减层加厚 FFN 演化，测试降低层调度开销） |
| **`b1_midloop_d384`** | `3 + 4×2 + 2` (Adjacent + LoRA-16) | **`9 / 13`** | `(384, 1024, 6/2, 64)` + SwiGLU | **`9 × 2`** | **主力均衡候选**：9 参数层宽表征，Fast 9L 搜索 + Deep 13L 精排 |
| **`b2_midloop_d320_kv1`** | `2 + 6×2 + 2` (Adjacent + LoRA-16) | **`10 / 16`** | `(320, 1088, 5/1, 64)` + SwiGLU | **`10 × 1`** | **极低内存深层候选**：结合 `a1` 的单头 KV 与 16 层深循环，严控 13 Pro 内存 |
| **`b3_midloop_gated`** | 同 `b1`，循环步间加轻量标量/通道门控 $`g_t = \sigma(W_g h)`$ | **`9 / 13`** | `(384, 1024, 6/2, 64)` + Residual Gate | **`9 × 2`** | 验证自适应残差门控（Relaxed/Gated Loop）能否进一步拉开复杂短语消歧增益 |

---

## 3. 三阶段训练与后训练方案（Training & Alignment Recipe）

### 3.1 Stage 1：双出口渐进知识蒸馏（Dual-Exit Progressive KD）
- **教师信号**：200M / 800M 同词表大模型提供的 `Top-K` 稀疏对数概率（Sparse Logits KD）+ 真实标签交叉熵。
- **双出口联合损失**：

```math
\mathcal{L}_{\mathrm{S1}} = (1 - \alpha) \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{fast}}, z^{\mathrm{teacher}}\big) + \alpha \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{deep}}, z^{\mathrm{teacher}}\big), \quad \alpha = 0.75
```

> [!TIP]
> 对 `z_fast` 保留 `0.25` 的蒸馏权重有两个预期作用：① 迫使前段 + 第 1 遍循环独立学成完备的拼音生成分布，保障端侧 Fast Path 搜索召回率；② 防止第 1 遍循环退化为空操作，迫使第 2 遍循环（`LoRA-1`）专注于修正第 1 遍留下的同音歧义残差。

### 3.2 Stage 2：多任务口语对齐 + 子词正则化（Colloquial Multi-Task + Subword Regularization）
1. **数据配比升级（在 `colloq-c40` 基础上扩充）**：
   - **55% Task 模式 `[BOS, CTX] c [READ] k [OUT] y [EOS]`**：覆盖全拼（65%）、纯声母简拼（20%）、首音节全拼+后续简拼/混拼（15%）；重点补充 **4–10 字日常动宾、数量、指令短语** 及 **跨消息换行上下文 `single_bos_nl`**（模拟真实聊天连续发送场景，解决一代的多轮边界退化问题）。
   - **45% 纯 LM 模式 `[BOS] c y`**：保证同一个模型在无拼音先验重排与连打预测（Next-phrase prediction）上的流畅度，消除 Task 头与 LM 头之间的分布撕裂。
2. **开启目标端 Subword Regularization（缓解少 Token 偏置）**：
   - 训练阶段对目标汉字文本 $`y`$ 调用 SentencePiece 采样编码 `sp.encode(y, enable_sampling=True, alpha=0.15, nbest_size=4)`（仅作用于输出端 $`y`$，`keys` 保持确定性编码）。
   - 让模型在训练期接触同一短语的不同子词粒度切分，缓解推理阶段短 token 组合虚高 1–2 nats 的系统性偏差。

### 3.3 Stage 3：自动化同音难例挖掘与双头偏好微调（Phonetic Hard-Negative SimPO）

专门针对占比 82% 的池内排序错误（`RankErr`），增设一个极短周期（约 Stage 2 步数的 5%–10%，小学习率 `1e-5`）的**序列级对比微调阶段**：

1. **全自动同音难例对构造（无需人工标注）**：
   - 在大规模口语训练集（严禁使用任何评估集）上运行 Rime 词典解码 + Stage 2 模型生成，收集候选集 $`\mathcal{C}(c, k)`$；
   - 筛选出高价值同音难例四元组 $`(c, k, y^+, y^-)`$（规模 5 万–15 万对）：要求 Stage 2 模型或 Rime 排在首位的是错句 $`y^-`$、真实目标为 $`y^+`$，且教师模型满足以下间隔条件（过滤掉本身模棱两可的噪声句）：

     ```math
     \frac{1}{\lvert y^+ \rvert}\log P_T(y^+ \mid c) - \frac{1}{\lvert y^- \rvert}\log P_T(y^- \mid c) > \delta
     ```

2. **双头长度归一化间隔损失（Dual-Head Margin / SimPO + SFT 锚定）**：
   同时在 Deep Path 的 Task 模式与 LM 模式下推开 $`y^+`$ 与 $`y^-`$ 的序列得分间隔：

   ```math
   r_{\mathrm{joint}}(y) = \frac{1}{\lvert y \rvert^{\eta}} \Big(\log P_{\theta}^{\mathrm{deep}}(y \mid c, k) + \lambda \log P_{\theta}^{\mathrm{deep}}(y \mid c)\Big), \quad \eta = 0.7,\ \lambda = 1.1
   ```

   ```math
   \mathcal{L}_{\mathrm{S3}} = -\log \sigma\Big(\beta \big(r_{\mathrm{joint}}(y^+) - r_{\mathrm{joint}}(y^-) - \gamma\big)\Big) + \mu \cdot \mathcal{L}_{\mathrm{SFT}}(y^+)
   ```

   - 其中 $`\mu = 0.5`$ 的正向 SFT 锚定项用于约束绝对对数概率校准（避免纯对比损失引起概率熵坍缩或长句退化）。

---

## 4. 端侧 Core ML 验收门禁与选型标准

新模型进入客户端集成前，须在离线评测集与两台基准真机上同时满足以下硬门禁：

| 维度 | 验收指标 | 硬门禁标准 | 对照基准 (`v2_c40` / `a1_deep_l18`) |
| :--- | :--- | :--- | :--- |
| **包体与量化** | `.mlmodelc` 总大小 / INT8 对齐 `max_abs` | `≤ 25.0 MiB` / `kv-int8 ≤ 3e-4` | `23.2–24.3 MiB` / `4.0e-5` |
| **旧机型内存红线** | iPhone 13 Pro 三函数加载后常驻 / 峰值 `phys_footprint` | **常驻 `≤ 66 MiB`，峰值 `≤ 88 MiB`** | `v2_c40`: `61.6 / 82.4 MiB`（淘汰一代 `a4` 的 `107 MiB`） |
| **冷启动延迟** | iPhone 13 Pro 单函数冷加载耗时 | **`≤ 1100 ms`** | `v2_c40`: `~450 ms`，`a0`: `~900 ms` |
| **实时推理延迟** | 13 Pro `p80 step16` (Fast) / `p80 score16` (Deep) | **`step16 ≤ 5.5 ms`，`score16 ≤ 26.5 ms`** | `v2_c40`: `5.18 / 22.7 ms`，`a1`: `6.14 / 26.4 ms` |
| **候选质量增益** | 口语研发集端到端统一候选池（全拼 / 简拼 Top-1） | 较同管线下的 `v2_c40` **全拼 `≥ +1.5%`、简拼 `≥ +2.0%`**，且错字集净值不为负 | `v2_c40` 新融合基线：`74.7%` (全拼) / `27.1%` (简拼) |

---

## 5. 分阶段推进路线图（Phased Roadmap）

1. **Phase 0：评测闭环前置（0.5 天）**
   - 将本次验证通过的「`Rime ∪ Gen` 统一候选池 Top-1 准确率」与「同音难例平均正负 Margin」脚本接入 `VimeML` 研发集验证回调，替代单一的静态 PPL 选型。
2. **Phase 1：架构小规模筛选 + 端侧硬件摸底（第 1 阶段）**
   - 在固定预训练/蒸馏步数预算下训出 `b0`、`b1`、`b2`、`b3` 四个架构臂；
   - **不等全套后训练跑完，先在 Mac 导出未精调权重的 `kvbatch-v5` 双出口 Core ML 包，上 13 Pro 实测内存峰值与延迟**：凡是 13 Pro 峰值内存 `> 88 MiB` 或 `score16 > 27 ms` 的结构先行淘汰，只留 1–2 个物理指标达标的胜出架构进入下一阶段。
3. **Phase 2：Stage 2 口语 + Subword Regularization 与 Stage 3 同音难例 SimPO（第 2 阶段）**
   - 对胜出的 1–2 个架构完成完整口语多任务微调与同音难例对比微调；
   - 在研发集上分别消融 Subword Regularization 与 Stage 3 SimPO 的独立涨点及校准稳定性。
4. **Phase 3：双真机盲测验收与键盘合入（收官阶段）**
   - 导出最终 INT8 混合量化包，接入客户端新的统一候选池仲裁管线，在保留盲测集与错字集上一次性通过验收后再评估上线。
