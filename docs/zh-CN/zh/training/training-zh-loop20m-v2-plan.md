# 下一代 `Loop-20M`（`Loop20M-v2`）模型架构设计与研发计划

2026-12-04 起草，训练前提交；2026-12-06 修订（见第 0 节）。本文是参考文本，英文版见 [docs/zh/training/training-zh-loop20m-v2-plan.md](../../../zh/training/training-zh-loop20m-v2-plan.md)。

> [!IMPORTANT]
> **研发与评估纪律**：全流程严格区分研发验证集（`development`）与盲测保留集，模型选型、超参搜索与难例挖掘严禁触碰任何保留盲测集；端侧最终准入须同时通过数值对齐门禁、口语端到端候选融合门禁以及旧机型（iPhone 13 Pro）内存/延迟红线。

---

## 0. 2026-12-06 修订摘要

对照[一代八臂消融报告](../reports/loop20m-ablation-20261130/record.md)与 [Core ML 双真机报告](../reports/mac-20261130/zh-loop20m-coreml.md)复核后，对原计划做以下修改，正文各节已同步：

1. **主线改为无循环窄深结构**：消融结论是 20M 的收益来自 Arch2 与有效深度，循环臂与无共享 `a1_deep_l18` 的差距都在 `±0.6 pt` 内（`p >= 0.39`）。主线改为 `b0_arch2_l12`，并加入 `a1_deep_l18` 作为全预算锚点；循环只保留 `b2` 一组作为探索，`b1` / `b3` 须先过随机权重的真机摸底才进入训练（第 2.3 节）。
2. **真机门槛前移到训练之前**：内存、延迟、冷启动与权重数值无关，改为用随机初始化权重导出 `kvbatch-v5`，在 13 Pro 上实测，并排查冷启动偏慢的原因（第 5 节 Phase 0b）。
3. **新增控制组：新配方先用在现有 `v2-c40` 上**：Stage 3 难负例训练与架构无关，先在 `c40` 上做，结果既能直接上线，也是新架构的对照（Phase 1）。
4. **Stage 3 奖励改为部署打分**：奖励直接用线上的 `gen + 1.6 × lm`，不做长度归一化（第 3.3 节）。
5. **少 token 偏置先试零训练修正**：打分时每个 token 加常数 $`\beta`$，作为子词正则的基线（第 3.2 节、Phase 0c）。
6. **统计要求**：进入确认的结构至少 2 个 seed，用成对检验判断是否超过 `c40`（第 4 节）。
7. **新建保留测试集**：现有口语 test 已用过一次，公开拼音 test 已用过两次。训练开始前新建并冻结 `ime-pinyin-zh-colloq-v1-r2` 与 `ime-pinyin-zh-v1-r2` 的 test（第 4.1 节、Phase 0d）。
8. **日文线**：`ja-v6` 暂不换 Arch2；只考虑把 Stage 3 配方移植到 `ja-v6-20m`，前提条件见第 6 节。

---

## 1. 背景与一代实测诊断（Why `Loop20M-v2`）

结合第一批 `loop20m` 五个代表臂（`a0`–`a7`，见[一代八臂消融报告](../reports/loop20m-ablation-20261130/record.md)）的[Core ML 与双真机实测](../reports/mac-20261130/zh-loop20m-coreml.md)以及 1548 题口语研发集离线拆账，现阶段的收益与短板已基本明确：

### 1.1 已验证成立的技术支点
1. **Core ML 循环权重完全去重**：`a2` / `a4` / `a7` 编译后 `.mlmodelc` 权重稳定在 `21.66–21.89 MiB`（总包 `24.3–24.9 MiB`），证明权重共享循环层在 Apple `mlprogram` INT8 对称分块量化（`block_size=32`）下不会发生权重展开复制。
2. **Step-wise LoRA 优于严格共享且量化友好**：`a4_adj_lora`（rank-16 LoRA）不仅精度全面高于无 LoRA 的 `a2_cycle_strict`，其 INT8 KV 对齐误差（`max_abs = 1.81e-5`）也低于部分无循环对照模型。
3. **与现网 `v2-20m-c40` 线性融合有增益**：尚未做口语微调的一代基座与 `v2-c40` 线性融合后，研发集全拼 Top-3 升至 `88.24%`（`+1.55%`）、简拼升至 `28.42% / 40.96%`。这是两个不同模型的集成效应，任何与 `c40` 有差异的模型都可能带来，不作为支持循环结构的证据。
4. **有效深度是 20M 的主要收益来源**：`a1_deep_l18`（18 层 `d=320`，无共享）在 50% Stage-1 预算下即领先 `a0` `+2.2 pt`（`p = 0.023`），45K 步 KD 后自重排 Top-1 `53.8%`，追平全预算 `ref-kd-base`；所有循环臂都没有与 `a1` 拉开差距。

### 1.2 一代暴露的三大核心瓶颈
1. **端侧物理瓶颈（全塔循环导致旧机型内存越界与精排偏慢）**：
   - `a4_adj_lora` 与 `a7_cycle_kvshare` 采用 `1 + 8×2 + 1 = 18` 有效层（`d=384, KV=2`），在 iPhone 13 Pro 上三函数加载后常驻/峰值 `phys_footprint` 升至 **`91.1–107.3 MiB`**（较 `v2_c40` / `a0` / `a1` 的 `82–85 MiB` 高出 `+22 MiB`，逼近 iOS 键盘扩展内存红线），冷加载达 `1.6–2.0 s`，`score_b16` 达 `34.6–36.5 ms`（慢 ~58%）。
   - `a7` 的跨轮 KV 共享（`share_loop_kv`）在 Core ML CPU 后端未降低物理内存峰值，反而因图调度开销拉高了延迟。`a7` 搜索 KV 只有 10 层，峰值仍与 `a4` 同为 `107.3 MiB`，说明多出的内存不来自 KV 缓存；具体来源尚未查明。
   - 反观窄深单 KV 头的 `a1_deep_l18`（`d=320, KV=1`），13 Pro 峰值内存仅 `85.0 MiB`，`score_b16` 仅 `25.5 ms`。
   - 冷加载：13 Pro 上 `a1` 的 `score` 函数冷加载 `1635 ms`，`a0` `919 ms`，`v2_c40` `467 ms`。Arch2 结构普遍比 `c40` 慢 2–3.5 倍，原因尚未查明（候选：RoPE 表与 GQA 展开的图初始化）。
2. **目标函数瓶颈（82% 错题为池内排序错误 `RankErr`）**：
   - 全拼 `Rime ∪ Gen` Top-16 候选池召回已达 **`95.35%`**，搜索剪枝错误仅占 **`1.0%`**，但大量中等长度同音短语（合成示例：“计时十分钟” vs “即使十分钟”）因缺乏序列级判别间隔训练，正负候选分差不足或被高频先验词反超。
3. **分词器与领域分布瓶颈**：
   - 存在显著的 **SentencePiece 少 Token 偏置**（错句 token 数少于正确句的比例接近 `2:1`，跨词边界黏连成更少子词的同音错切分压过正确的多子词搭配）；
   - 一代 `loop20m` 尚未经过口语对话多轮微调（[colloq-c40](training-zh-colloq-plan.md)）与纯声母简拼强化，单模型口语准确率（`73.77%`）仍落后于做过口语微调的 `v2-c40`（`75.45%`）。

---

## 2. `Loop20M-v2` 核心架构设计

核心设计原则：**主线用无循环窄深结构拿有效深度，用单 KV 头严控内存；循环与双出口作为探索臂，只有通过真机门槛才进入训练。**

### 2.1 中段局部循环（Middle-Only Selective Looping）+ 单向相邻 LoRA（探索臂）

不再将全部 8 个中间层整体循环 2 遍，而是将网络划分为三段职责明确的模块：
- **Encoder Stem（前段词法/音节对齐层）**：$`L_{\mathrm{pre}}`$ 层，不循环；将输入汉字上下文与 `[READ] keys [OUT]` 拼音序列映射为对齐的音节-词素表征；
- **Latent Refinement Core（中段语义消歧核心）**：$`L_{\mathrm{loop}}`$ 层、循环 `2` 遍（Adjacent + Step-specific LoRA rank-16 + 独立 Step RMSNorm）；采用一代实测局部性最好的 **Adjacent 相邻展开**；
- **Decoder Head（末段子词投影层）**：$`L_{\mathrm{post}} = 2`$ 层，不循环 + Tied Embedding LM Head；将精炼后的语义隐状态投影回 12,288 维子词空间。

### 2.2 双出口计算图（Shared-Weight Dual-Exit：搜索 1 遍、精排 2 遍）

在端侧一次停顿生成中，`scored`（受限 Beam Search 单步扩展）要连续调用 **15–28 次**，占总耗时的 80% 以上，而我们已测出 `beam=16` 候选池召回可达 `93%+`；真正决定最终 Top-1 胜负的 `score_b16`（对统一候选池批量精排）**只调用 1 次**。

```mermaid
flowchart LR
    In["Input IDs"] --> Stem["Stem Layers"]
    Stem --> Loop1["Middle Core: Pass 1 (LoRA-0)"]
    Loop1 --> ExitGate{"Inference Mode"}
    ExitGate -->|"Fast Path: prefix / scored (Beam Search)"| PostFast["Post Layers (2L) + Tied Head"]
    ExitGate -->|"Deep Path: score_b16 (Pool Reranking)"| Loop2["Middle Core: Pass 2 (LoRA-1)"]
    Loop2 --> PostDeep["Post Layers (2L, Shared) + Tied Head"]
```

- **训练期**：前向同时算出 Pass-1 出口与 Pass-2 出口，联合回传梯度，零额外参数（`Post Layers` 与 `LM Head` 完全共享）。
- **Core ML 导出期（`kvbatch-v5`）**：`prefix` 与 `scored` 绑定 Fast Path，`score` 绑定 Deep Path。Deep Path 的延迟按一代实测外推（见第 2.3 节说明），须在 Phase 0b 实测确认。

### 2.3 候选实验臂矩阵（全部锁定 ~20.0M 参数量、`vocab=12288`）

| 实验臂代号 | 拓扑结构 `(Pre + Loop×2 + Post)` | 有效深度 (Fast / Deep) | 维度 `(d, FFN, H / KV_H, D_h)` | KV 层数 (Search) | 定位 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`a1_deep_l18`** | `18` 层无循环（一代已测） | `18 / 18` | `(320, 672, 5/1, 64)` + SwiGLU | `18 × 1` | **锚点**：一代最佳，全预算重训作为已知参照 |
| **`b0_arch2_l12`** | `12` 层无循环 | `12 / 12` | `(320, 1152, 5/1, 64)` + SwiGLU | `12 × 1` | **主线候选**：由 `a1` 减层加厚 FFN，测试更少层调度能否保住质量、换来更快冷启动与搜索 |
| **`b2_midloop_d320_kv1`** | `2 + 6×2 + 2` (Adjacent + LoRA-16) | `10 / 16` | `(320, 1088, 5/1, 64)` + SwiGLU | `10 × 1` | **唯一循环探索臂**：单 KV 头，Deep 16 层；按 `a1` 外推 `score16` 约 `22.6 ms` 加 LoRA 开销 |
| `b1_midloop_d384` | `3 + 4×2 + 2` (Adjacent + LoRA-16) | `9 / 13` | `(384, 1024, 6/2, 64)` + SwiGLU | `9 × 2` | 有条件：仅当 Phase 0b 实测过门槛才训练 |
| `b3_midloop_gated` | 同 `b1`，加步间门控 $`g_t = \sigma(W_g h)`$ | `9 / 13` | `(384, 1024, 6/2, 64)` + Residual Gate | `9 × 2` | 有条件：同 `b1` |

**`b1` / `b3` 改为有条件的原因**：13 Pro 上 `score16`（p48）9 层 `d=384` 的 `v2_c40` 为 `21.70 ms`，18 层 `d=384` 的 `a4` 为 `34.58 ms`，按层线性插值 13 层约 `27.4 ms`，未计 LoRA 已超过 `26.5 ms` 门槛；它们仍是 `d=384` 循环结构，可能踩到 `a4` / `a7` 同样未查明的 `107 MiB` 峰值。

---

## 3. 三阶段训练与后训练方案（Training & Alignment Recipe）

### 3.1 Stage 1：知识蒸馏（循环臂为双出口渐进蒸馏）
- **教师信号**：200M / 800M 同词表大模型提供的 `Top-K` 稀疏对数概率（Sparse Logits KD）+ 真实标签交叉熵。
- **无循环臂**（`a1`、`b0`）：单出口 KD，与 `ref-kd-base` 相同。
- **循环臂双出口联合损失**：

```math
\mathcal{L}_{\mathrm{S1}} = (1 - \alpha) \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{fast}}, z^{\mathrm{teacher}}\big) + \alpha \cdot \mathcal{L}_{\mathrm{KD}}\big(z^{\mathrm{deep}}, z^{\mathrm{teacher}}\big), \quad \alpha = 0.75
```

> [!TIP]
> 对 `z_fast` 保留 `0.25` 的蒸馏权重有两个预期作用：① 迫使前段 + 第 1 遍循环独立学成完备的拼音生成分布，保障端侧 Fast Path 搜索召回率；② 防止第 1 遍循环退化为空操作，迫使第 2 遍循环（`LoRA-1`）专注于修正第 1 遍留下的同音歧义残差。

### 3.2 Stage 2：多任务口语对齐 + 子词正则化（Colloquial Multi-Task + Subword Regularization）
1. **数据配比升级（在 `colloq-c40` 基础上扩充）**：
   - **55% Task 模式 `[BOS, CTX] c [READ] k [OUT] y [EOS]`**：覆盖全拼（65%）、纯声母简拼（20%）、首音节全拼+后续简拼/混拼（15%）；重点补充 **4–10 字日常动宾、数量、指令短语** 及 **跨消息换行上下文 `single_bos_nl`**（模拟真实聊天连续发送场景，解决一代的多轮边界退化问题）。
   - **45% 纯 LM 模式 `[BOS] c y`**：保证同一个模型在无拼音先验重排与连打预测（Next-phrase prediction）上的流畅度，消除 Task 头与 LM 头之间的分布撕裂。
2. **零训练基线：每 token 常数修正 $`\beta`$**：
   - 打分时把候选分改为 $`s(y) + \beta \cdot n_{\mathrm{tok}}(y)`$，$`\beta`$ 在口语研发集上标定，零训练成本。
   - 子词正则须在研发集上超过这一基线才保留。
3. **目标端 Subword Regularization（缓解少 Token 偏置）**：
   - 训练阶段对目标汉字文本 $`y`$ 调用 SentencePiece 采样编码 `sp.encode(y, enable_sampling=True, alpha=0.15, nbest_size=4)`（仅作用于输出端 $`y`$，`keys` 保持确定性编码）。
   - 副作用：训练时概率摊到多种切分上，推理时只对确定性切分打分，单一切分的 $`\log P`$ 会被整体压低，且压低程度随切分数变化。须与第 2 项一起做独立消融。

### 3.3 Stage 3：自动化同音难例挖掘与双头偏好微调（Phonetic Hard-Negative SimPO）

专门针对占比 82% 的池内排序错误（`RankErr`），增设一个极短周期（约 Stage 2 步数的 5%–10%，小学习率 `1e-5`）的**序列级对比微调阶段**。这一阶段与架构无关，先在现有 `v2-c40` 上做（Phase 1）。

**1. 全自动同音难例对构造（无需人工标注）**

- 在大规模口语训练集（严禁使用任何评估集）上运行 Rime 词典解码 + 当前模型生成，收集候选集 $`\mathcal{C}(c, k)`$；
- 筛选出同音难例四元组 $`(c, k, y^+, y^-)`$（规模 5 万–15 万对）：要求当前模型按部署打分排在首位的是错句 $`y^-`$、真实目标为 $`y^+`$，且教师模型满足以下间隔条件（过滤掉本身模棱两可的噪声句）。中文同一拼音的正负例字数相同，间隔不做长度归一化：

```math
\log P_T(y^+ \mid c) - \log P_T(y^- \mid c) > \delta
```

**2. 奖励等于部署打分（SimPO + SFT 锚定）**

- 线上排序分是不做长度归一化的 `gen + 1.6 × lm`，奖励与之一致：

```math
r(y) = \log P_{\theta}(y \mid c, k) + \lambda \log P_{\theta}(y \mid c), \quad \lambda = 1.6
```

```math
\mathcal{L}_{\mathrm{S3}} = -\log \sigma\Big(\beta_{\mathrm{S3}} \big(r(y^+) - r(y^-) - \gamma\big)\Big) + \mu \cdot \mathcal{L}_{\mathrm{SFT}}(y^+)
```

- 不使用 $`1/\lvert y \rvert^{\eta}`$ 归一化：中文同音候选字数相同，按字数归一化不改变排序；按 token 数归一化会重新引入第 1.2 节的 token 数偏置。若要改推理打分公式，训练奖励与推理必须同时改。
- 其中 $`\mu = 0.5`$ 的正向 SFT 锚定项用于约束绝对对数概率校准（避免纯对比损失引起概率熵坍缩或长句退化）。
- 双出口臂的 $`r`$ 用 Deep Path 计算。

---

## 4. 端侧 Core ML 验收门禁与选型标准

新模型进入客户端集成前，须在离线评测集与两台基准真机上同时满足以下硬门禁：

| 维度 | 验收指标 | 硬门禁标准 | 对照基准 (`v2_c40` / `a1_deep_l18`) |
| :--- | :--- | :--- | :--- |
| **包体与量化** | `.mlmodelc` 总大小 / INT8 对齐 `max_abs` | `≤ 25.0 MiB` / `kv-int8 ≤ 3e-4` | `23.2–24.3 MiB` / `4.0e-5` |
| **旧机型内存红线** | iPhone 13 Pro 三函数加载后常驻 / 峰值 `phys_footprint` | **常驻 `≤ 66 MiB`，峰值 `≤ 88 MiB`** | `v2_c40`: `61.6 / 82.4 MiB`，`a1`: `62.4 / 85.0 MiB` |
| **冷启动延迟** | iPhone 13 Pro 单函数冷加载耗时 | **`≤ 1100 ms`** | `v2_c40`: `467 ms`，`a0`: `919 ms`，`a1`: `1635 ms`（未达标，Phase 0b 排查） |
| **实时推理延迟** | 13 Pro `p80 step16` (Fast) / `p80 score16` (Deep) | **`step16 ≤ 5.5 ms`，`score16 ≤ 26.5 ms`** | `v2_c40`: `5.18 / 22.7 ms`，`a1`: `6.14 / 26.4 ms` |
| **研发集质量** | 口语研发集端到端统一候选池（全拼 / 简拼 Top-1） | 较同管线下的 `v2_c40` **全拼 `≥ +1.5%`、简拼 `≥ +2.0%`**，且错字集净值不为负 | `v2_c40` 新融合基线：`74.7%` (全拼) / `27.1%` (简拼) |
| **统计** | seed 数与检验 | 进入确认的每个结构 **≥ 2 个 seed**，两个 seed 都过研发集门槛；对 `c40` 用句子聚类的成对符号翻转检验 | 一代消融为单 seed，多数差距在 `±1 pt` 内 |

`a1` 的 `step16` 也略超门槛（`6.14 ms` 对 `5.5 ms`），`b0` 层数更少，预期改善，以 Phase 0b 实测为准。

### 4.1 保留测试集

| 测试集 | 状态 | 本计划用途 |
| :--- | :--- | :--- |
| `ime-pinyin-zh-colloq-v1-r1` test（775 句） | 2026-11-23 `colloq-c40` 确认时用过 1 次 | 不再用于确认 |
| `ime-pinyin-zh-v1-r1` test（576 句） | 用过 2 次（v2-20m 与 `colloq-c40` 确认） | 不再用于确认 |
| `ime-standard-zh-v1-r1` 盲测全拼重排 | 多次使用 | 只作描述性护栏 |
| **`ime-pinyin-zh-colloq-v1-r2` test**（新建） | Phase 0d 构建并冻结 | 主假设 |
| **`ime-pinyin-zh-v1-r2` test**（新建） | Phase 0d 构建并冻结 | 公开拼音护栏 |

新集构建规则：
- 用 r1 的同一管线（[prepare_pinyin_colloq_zh.py](../../../../scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py)、[prepare_pinyin_ime_zh.py](../../../../scripts/zh/benchmarks/prepare_pinyin_ime_zh.py)）、新的种子，排除 r1 两个 split 用过的每个对话与文档。
- 贴吧 heldout 只有 45 帖，r1 已基本用完；口语 r2 不再取贴吧，它的 200 句配额分给豆瓣与 MMChat 各 100。
- 与全部训练语料做重叠筛查后冻结，development 与 test 各一半。r2 的 development 只用于描述，选型仍用 r1 development。
- 冻结后新增的任何训练来源（包括 Stage 3 难例池）都要先与 r2 test 做重叠筛查，命中的训练文档删掉，test 不动。

**Phase 0d 冻结记录（2026-12-08）**：

| 测试集 | 草稿数 | 全量训练语料查重删除 | 冻结 `development`（句 / 输入） | 冻结 `test`（句 / 输入） | manifest SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `ime-pinyin-zh-colloq-v1-r2`（[manifest](../../../../outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json)） | 2,000（`lccc` 600、`r1` 600、`douban` 400、`mmchat` 400） | 415（`r1` 221、`lccc` 104、`mmchat` 82、`douban` 8） | 788 / 4,638 | 797 / 4,710 | `6018542b…` |
| `ime-pinyin-zh-v1-r2`（[manifest](../../../../outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2/manifest.json)） | 1,200（四来源各 300，无短缺） | 77（`kdconv` 28、`cped` 17、`risawoz` 17、`crosswoz` 15） | 559 / 3,346 | 564 / 3,372 | `1561cfbc…` |
| `ime-pinyin-zh-newword-v1` test 版（[manifest](../../../../outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2/manifest.json)） | `a` 157 / `b` 156 / `o` 157（1 条 `ORG` 无伙伴句；出自上述两个 r2 `test`） | 0 簇 | — | `a` 157 / 940、`b` 156 / 934、`o` 157 / 934 | `6084a42f…` |

- 偏离：`ime-pinyin-zh-v1-r2` 四个对话来源均够 300 条（0 短缺）；两轮口语筛选结果位于同一目录时，[prepare_pinyin_colloq_zh.py](../../../../scripts/zh/benchmarks/prepare_pinyin_colloq_zh.py) 优先读取 `*-heldout-screen-*.jsonl` 再回退到 `*-screen-*.jsonl`，以避免后续训练集短句 `sha1[:16]` 碰撞未审 heldout 对话并保持 r1 逐字节可复现；全量查重覆盖 176 个训练文件（161,684,216 篇）。

---

## 5. 分阶段推进路线图（Phased Roadmap）

1. **Phase 0：不训练的准备工作**
   - **0a 评测闭环**（0.5 天）：将「`Rime ∪ Gen` 统一候选池 Top-1 准确率」与「同音难例平均正负 Margin」脚本接入研发集验证回调，替代单一的静态 PPL 选型。
   - **0b 随机权重真机摸底**（约 1 天，Mac 与真机）：`a1`、`b0`、`b1`、`b2`、`b3` 用随机初始化权重导出 `kvbatch-v5` hybrid-INT8 包，在 13 Pro 上测常驻/峰值内存、冷加载、`step16` 与 `score16`。同时排查冷启动：对 `a1` / `b0` 分别试 RoPE 表预计算为常量、GQA 改用另一种展开写法，比较冷加载。不过门槛的结构不进入训练。
   - **0c 零训练 token 修正**：在 `c40` 的口语研发集打分上标定 $`\beta`$，报告 Top-1 变化。
   - **0d 新建保留测试集**（约 1 天）：按第 4.1 节构建并冻结两个 r2 集，在任何新训练开始前提交 manifest。
2. **Phase 1：在 `v2-c40` 上做 Stage 3**
   - 按第 3.3 节在 `c40` 上挖难例、做 SimPO，研发集上报告 Top-1、Margin 与 Standard 重排。
   - 若研发集达标，可单独走 r2 预注册确认，通过即替换现网 `v2-20m`，不需要改 Core ML 与客户端。
   - 结果作为 Phase 2 的配方对照。
3. **Phase 2：全预算训练**
   - Phase 0b 过关的结构按全预算 Stage 1 KD + Stage 2 + Phase 1 配方训练，每个结构 2 个 seed。
   - 在研发集上分别消融 $`\beta`$ 修正、Subword Regularization 与 Stage 3 的独立涨点。
4. **Phase 3：预注册确认与键盘合入**
   - 先提交确认计划与代码，再在 r2 test 上做一次性确认（主假设：口语 r2 test 上 Top-1 高于 `c40`；护栏：公开拼音 r2 test 不显著下降）。
   - 导出最终 INT8 混合量化包，双真机复测门槛后接入客户端。

---

## 6. 日文线

`vimeml-ja-v6` 效果良好，日文暂不换 Arch2（需要重新预训练，v6 预训练约 108 万步）。如果把 Stage 3 配方移植到 `ja-v6-20m`，需先满足：

1. **误差分解**：在日文开发集上算 `AzooKey ∪ Gen` 池召回率，以及排序错误与召回失败各占多少；排序错误占比高时才做难负例。
2. **写法变体不作负例**：日文同一读音有汉字、假名等多种正确写法，宽松 Top-1 都算对；难例挖掘必须把这些变体排除出负例。
3. **奖励不做长度归一化**：日文同读音候选字数可以不同，与第 3.3 节一致，奖励用部署打分 `gen + 1.6 × lm`。
4. **新的保留测试集**：`ime-kana-ja-v1` 与 `ime-kana-ja-colloq-v1` 的 test 均已用过，确认前需新建并冻结日文 test。
