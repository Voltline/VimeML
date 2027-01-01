<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vimeml-logo-dark.svg">
  <img src="docs/assets/vimeml-logo.svg" width="128" height="128" alt="VimeML">
</picture>

# VimeML

[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-Voltline-FFD21E)](https://huggingface.co/Voltline) ![Languages](https://img.shields.io/badge/languages-%E4%B8%AD%E6%96%87%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20English-2474F5) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-training%20%26%20desktop-EE4C2C?logo=pytorch&logoColor=white) ![Core ML](https://img.shields.io/badge/Core%20ML-INT8%20on%20iPhone-black?logo=apple&logoColor=white) [![License](https://img.shields.io/badge/license-GPL--3.0--or--later-green)](LICENSE)

</div>

为 Vime 输入法训练的小型因果语言模型。

- **中文**：移动端 `vimeml-zh-v3-20m`（9L 6:1 纯融合 MQA，`17.78M` 参数）与桌面端 `vimeml-zh-v2-{200m,800m}` 直接从拼音按键生成整句，同时给 librime（雾凇）候选重排、预测下一个词，三件事由同一个模型完成。
- **日文**：移动端 `vimeml-ja-v7-20m`（8L 6:1 纯融合 MQA，`16.33M` 参数，`kvbatch-v5` / `VML2`）与桌面端 `vimeml-ja-v6-200m` 直接从假名读音生成转换结果，并利用左文把 AzooKey 候选和自己生成的候选一起重排。
- **三语**：`vimeml-multi-v1` 在共享 32,768 词表下提供 `1b`（`1,041.9M`）与蒸馏 `200m`（`202.7M`）桌面 PyTorch 模型，覆盖中文拼音生成/重排/联想、日文假名生成/重排与英文纯 LM 下一词/前缀补全。

这些是输入法专用的自定义 PyTorch 模型，不是指令微调助手，也不接入 Transformers `AutoModel`。

[English README](README.md) · [中文文档索引](docs/zh-CN/index.md) · [中文模型卡](docs/zh-CN/model-card.md) · [许可与归属](NOTICE.md)

## 已发布模型

| 模型 | 语言 | 参数量 | 用途 | Hugging Face |
| --- | --- | ---: | --- | --- |
| **vimeml-zh-v3-20m** | 中文 | 17,776,896 | iPhone/Android：拼音生成、Rime 重排、联想（纯融合 MQA，`s7_b12_g4`，记 `12/13` 守门 2b 偏离） | [Voltline/vimeml-zh-v3](https://huggingface.co/Voltline/vimeml-zh-v3) `20m/` |
| vimeml-zh-v2-20m | 中文 | 20,036,736 | iPhone：拼音生成、Rime 重排、联想（Core ML INT8）；移动端已由 v3-20m 接替 | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `20m/` |
| **vimeml-zh-v2-200m** | 中文 | 193,625,088 | 桌面（PyTorch、GPU）：同样三项任务 | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `200m/` |
| **vimeml-zh-v2-800m** | 中文 | 776,524,928 | 桌面（PyTorch、GPU）：同样三项任务，准确率最高 | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `800m/` |
| vimeml-tiny-zh-v1 | 中文 | 20,036,736 | iPhone：Rime 重排与联想；Vime 中已由 v2-20m 取代（不作回退） | [Voltline/vimeml-tiny-zh-v1](https://huggingface.co/Voltline/vimeml-tiny-zh-v1) |
| **vimeml-ja-v7-20m** | 日文 | 16,326,016 | iPhone：假名生成与 AzooKey 重排（纯融合 MQA `kvbatch-v5` / `VML2`） | [Voltline/vimeml-ja-v7](https://huggingface.co/Voltline/vimeml-ja-v7) `20m/` |
| vimeml-ja-v6-20m | 日文 | 20,036,736 | iPhone：假名生成与 AzooKey 重排（Core ML INT8）；移动端已由 v7-20m 接替 | [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) `20m/` |
| **vimeml-ja-v6-200m** | 日文 | 193,625,088 | 桌面（PyTorch、GPU）：假名生成与 AzooKey 重排 | [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) `200m/` |
| V4.2 | 日文 | 15,070,848 | iPhone：AzooKey 重排；Vime 中已由 v6-20m 取代（不作回退） | [Voltline/vimeml-tiny-ja-v4.2](https://huggingface.co/Voltline/vimeml-tiny-ja-v4.2) |
| V2.1 | 日文 | 12,537,920 | 上一部署版本 | [Voltline/vimeml-tiny-ja-v2.1](https://huggingface.co/Voltline/vimeml-tiny-ja-v2.1) |
| **vimeml-multi-v1-1b** | 中 / 日 / 英 | 1,041,855,232 | 桌面（PyTorch）：中文拼音、日文假名、英文联想与前缀补全 | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |
| **vimeml-multi-v1-200m** | 中 / 日 / 英 | 202,670,976 | 桌面（PyTorch，1B 蒸馏）：轻量三语伴随版本（含中文口语偏差说明） | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |
| V1 | 日文 | 7,386,624 | 基线 | [Voltline/vimeml-tiny-ja-v1](https://huggingface.co/Voltline/vimeml-tiny-ja-v1) |

每个发布包含推理权重（不含优化器状态）、分词器、Core ML 包、冻结的源码副本和聚合评测结果。训练 checkpoint、语料和私有基准文本不公开。

## 中文

### v3：移动端纯融合 MQA 架构

| 模型 | 平台 | 状态 |
| --- | --- | --- |
| `vimeml-zh-v3-20m` | iPhone / Android | 2026-12-29 发布（`w6_m9_d384_s2`，默认 `v3_s7_b12_g4`，`CONT_ID = 37`，记守门 2b 偏离） |

`vimeml-zh-v3-20m`（`tiny_gpt_zh_v3`）采用 9 层、`d_model = d_emb = 384`、6:1 纯融合 MQA（`Q = 6, KV = 1, head_dim = 64`）、SwiGLU `960`、`RoPE`（`theta = 10000`）、分头 `QK-norm`、0 层 `ShortConv`、无 `qkv_conv`、共享输出头与 12,288 词分词器（`17,776,896` 参数，KV 缓存缩小至 `v2-20m` 的 `1/6`）。训练链路为 Stage 1（`zh13-12k-fresh-s2-c128`）→ 200M 蒸馏 → `colloq-c40` → `rs-p05` → `inc-kl`（`4,000` 步，`CONT_ID = 37`）。

2026-12-29 预注册确认（`r2` test 第三次打开及 `ime-standard-zh-v1-r1` blind，[报告](docs/zh-CN/zh/reports/zh-v3-20m-confirmation-20261229/report.md)）：`12 / 13` 项通过（同策略 `v3_cons_s7` 与全量/Standard blind 相关的 `10 / 10` 项全部通过；门控 `v3_s7_b12_g4` 专项 `2 / 3` 通过）。`H1a`（`cons_s7` `Flip ≥1c` 对 `rs-p05`）：`26.98% → 25.19%`（`−1,270`，`−1.79` pt，`p = 5.00e-05`）；`H1b`（`s7_b12_g4` `Flip ≥1c` 对 `rs-p05`）：`−471`（`−0.66` pt，`p = 0.0083`）；新词 `B` 对 `colloq-c40`：`+5.35` pt（`p = 0.0019`）；`Standard blind`：full `94.46%`（`1,365/1,445`，`p ≥ 0.132`），abbrev `35.27%`（`340/964`，`inc-kl-r2` `333`）。发布记录守门 2b 偏离：`v3_s7_b12_g4`（`beam = 12, rescore_top_k = 4`）相对 `inc-kl-r2`（`cons_s7`，`beam = 16`）在线 Top-1 为 `38.41%` 对 `39.94%`（`−1.5287` pt，超出 `−1.50` pt 界值 `0.0287` pt，`p = 0.0125`；拆分为模型容量差 `−0.40` pt 与束宽/重排门控 `−1.13` pt）。

Mac Core ML `kvbatch-v5`（`INT8 block-32`，FP32 计算）上 125 例搜索一致 `124/125`，Swift 4 策略增量一致率 `97.23%`，退格 `20/20`。iPhone 13 Pro（240 题，`zh.pauseDelayMs = 0`）上 `v3_s7_b12_g4` `f150` Top-1 为 `122/240`（`50.83%`，0 冻结掉点；`v2` `120/240`），`e2e p50/p95 = 63.6/109.0 ms`（`−7.0/−10.0 ms`），`13+` 音节 `60.3/95.9 ms`，3×65s `p50` 漂移 `−0.3 ms`，稳态 `phys_footprint` 峰值 `30.17 MiB`（`ΔPeak +19.83 MiB`，较 `v2` `−51.4%`）（[Mac 与 13 Pro 报告](docs/zh-CN/zh/mac/mac-zh-v3-20m.md)、[发布范围](docs/zh-CN/zh/release-zh-v3-plan.md)）。桌面 `200M` 与 `800M` 继续沿用 [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2)。

### v2：拼音生成整句

| 模型 | 平台 | 状态 |
| --- | --- | --- |
| `vimeml-zh-v2-20m` | iPhone | 2026-11-23 发布（`colloq-c40`），2026-12-08 更新（`rs-p05`），2026-12-22 确认（`inc-kl-r2` + `cons_s7_cb06`） |
| `vimeml-zh-v2-200m` | 桌面 | 2026-11-23 发布（`200m/`；公开拼音 54.7%） |
| `vimeml-zh-v2-800m` | 桌面 | 2026-11-24 发布（`800m/`；公开拼音 63.3%） |

v2 都沿用 v1 的 12,288 词分词器。提示由光标前的文本（最多 64 字）和按键组成，按键可以是全拼、首字母或混合简拼。束搜索按键位分桶，每个位置保留 16 条，一个字只有在读音或声母与后续按键匹配时才能加入。前 10 句再由同一个模型在语言模型模式下重打分。

**vimeml-zh-v2-20m** 从 v1 出发，依次经过拼音任务训练、200M 蒸馏、口语后训练（`colloq-c40`）、新词复用（`rs-p05`）与全量回放 KL 增量稳定化续训（`inc-kl-r2`，`CONT_ID = 37`）（[训练过程与方法](https://huggingface.co/Voltline/vimeml-zh-v2)）。2026-12-22 预注册确认结果（`r2` 第二次打开对 `rs-p05` 及 `Standard blind`；早期 `r1` test 数字见历史报告）：

| 测试集 | 基线 | `inc-kl-r2` | 说明 |
| --- | ---: | ---: | --- |
| `ime-pinyin-zh-colloq-v1-r2` test 在线 `cons_s7` `Flip ≥1c` | `26.98%`（`19,113`） | **`25.32%`（`17,938`）** | `−1,175`，`−1.66` pt，`p = 5.00e-05`（在线 Top-1 `39.19% → 39.94%`） |
| `ime-pinyin-zh-colloq-v1-r2` test 全量自重打分 Top-1 | `42.36%`（`rs-p05`） | **`42.42%`** | `+0.06` pt，`p = 0.892` |
| `ime-pinyin-zh-v1-r2` test 全量自重打分 Top-1 | `54.36%`（`rs-p05`） | **`54.30%`** | `−0.06` pt，`p = 0.934` |
| `ime-pinyin-zh-newword-v1` test `B` 自重打分 Top-1 | `24.73%`（`c40`）/ `31.16%`（`rs-p05`） | **`30.73%`** | 对 `c40` `+6.00` pt（`p = 5.00e-05`），对 `rs-p05` `−0.43` pt（`p = 0.652`） |
| `ime-standard-zh-v1-r1` blind 全拼重排 | `93.77%`（`zh-v1`）/ `94.33%`（`rs-p05`） | **`94.60%`（`1,367/1,445`）** | 对 `zh-v1` `+24/−12`（`p = 0.0652`），对 `rs-p05` `+5/−1`（`p = 0.219`） |

报告：[v2-20m 确认](docs/zh-CN/zh/reports/zh-v2-confirmation-20261120/report.md)、[口语确认](docs/zh-CN/zh/reports/zh-colloq-confirmation-20261123/report.md)、[新词复用确认](docs/zh-CN/zh/reports/zh-newword-reuse-confirmation-20261208/report.md)、[增量稳定化确认](docs/zh-CN/zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md)、[发布范围](docs/zh-CN/zh/release-zh-v2-plan.md)。

手机上 v2-20m（`inc-kl-r2`）是一个批量 KV v4 的 Core ML INT8 包（`23,271,109` 字节，`.mlmodelc` `22 MB`），配合单分支音节共识滑窗（默认 `cons_s7_cb06`，`cont_id = 37`）。Mac 对齐 `max_abs = 5.82e-05`（125 例 fixture `123/125`，Swift 逐键增量一致率 `97.74%`，退格 `10/10`）。iPhone 13 Pro（240 题配对，`zh.pauseDelayMs = 0`）上 `>150 ms` 列表变化率从 `14.6%`（简拼 `25.0%`）降至 **`0.0%`**，150 ms 冻结实用口径 Top-1 `49.2% → 51.2%`，`13+` 音节 `p95` 从 `288.5 ms` 封顶至 `106–111 ms`，200 秒连续打字 `phys_footprint` 峰值 `41.52 MiB`（[inc-kl-r2 Mac 与 13 Pro 报告](docs/zh-CN/zh/mac/mac-zh-v2-20m-inc-kl-r2.md)）。

桌面模型用 PyTorch 运行。笔记本 GPU 上用 CUDA graph + FP16，200M 每个输入（含搜索和重打分）p50/p95 为 83/205 ms（[桌面延迟](docs/zh/reports/zh-desktop-latency-20261118/report.md)（英文））。它在公开拼音 test 上为 54.7%（全拼 86.5%），Standard 重排 95.2%，v1 为 93.8%（[200M 确认](docs/zh-CN/zh/reports/zh-v2-200m-confirmation-20261123/report.md)）。800M（第二版架构，开发集上取代第一版：[arch2 评测](docs/zh-CN/zh/reports/zh-800m-arch2-eval-20261123/report.md)）在同一 test 上为 63.3%（全拼 88.7%），比 200M 高 8.6 个点，Standard 重排 95.3%（[800M 确认](docs/zh-CN/zh/reports/zh-v2-800m-confirmation-20261124/report.md)）。

### v1：候选重排

`vimeml-tiny-zh-v1` 利用左文重排 librime + 雾凇的拼音候选。模型随机初始化，在 224 亿字清洗过的 FineWeb2 `cmn_Hani` 网页文本和 LCCC 对话上训练；代码和产物路径用内部代号 `zh13`。Hugging Face 发布包含无状态 Core ML 包和批量 KV 包（直到 v4：共享前缀、单个 multifunction 包）。

`ime-standard-zh-v1-r1` blind 精确 Top-1（CrossWOZ、RiSAWOZ、KdConv 对话；标签经 AI 审核）。模型在冻结的雾凇 20 候选池上重排：

| 系统 | 全拼 /1,445 | 简拼 /964 |
| --- | ---: | ---: |
| **vimeml-tiny-zh-v1** | **93.8%** | **35.0%** |
| Qwen2.5-0.5B，同一候选池和打分 | 91.8% | 31.0% |
| Qwen3-0.6B-Base，同一候选池和打分 | 89.2% | 30.6% |
| 雾凇 + 万象语法模型 | 82.2% | 15.7% |
| 雾凇（候选池来源） | 72.2% | 14.6% |

预注册的对 Rime 确认通过（+329/−19，p = 3.6e-74）。报告：[实验计划](docs/zh-CN/zh/training/training-zh-v1-plan.md)、[训练记录](docs/zh-CN/zh/reports/zh-v1-20261110/training.md)、[blind 与对照基线](docs/zh-CN/zh/reports/zh-v1-20261111/blind-and-baselines.md)、[iOS 发布](docs/zh-CN/zh/reports/zh-v1-20261111/ios-release.md)。

## 日文

### v7：移动端纯融合 MQA 架构

| 模型 | 目标 | 状态 |
| --- | --- | --- |
| `vimeml-ja-v7-20m` | iPhone / 移动端 | 2027-01-01 确认通过（`jv7_m8_d384_s1-c40`，`kvbatch-v5` / `VML2`） |

`vimeml-ja-v7-20m`（`tiny_gpt_zh_v3`）将移动端日文生成与 AzooKey 重排迁移至 8 层、`d_model = d_emb = 384`、6:1 纯融合 MQA（`Q = 6, KV = 1, head_dim = 64`）、SwiGLU `960`、`RoPE`、分头 `QK-norm`、0 层 `ShortConv`（`16,326,016` 参数），与中文 `vimeml-zh-v3-20m` 统一收口至 `kvbatch-v5` / `VML2`。2027-01-01 预注册确认（`ime-kana-ja-v1` 与 `ime-kana-ja-colloq-v1` test 第三次打开，[报告](docs/zh-CN/ja/reports/ja-v7-20m-confirmation-20270101/report.md)）：`H1` 通过（kana 宽松 Top-1 `510 → 526/600`，`+16`，`p = 0.0231`），两项 `v6-20m` 守门均通过（kana `−2`，`p = 0.7949`，严格 Top-1 `+9` `73.17% vs 71.67%`；colloq `+1`，`p = 1.0`），`H2` 未通过（不声称准确率超越 `v6-20m`），0 回退。iPhone 13 Pro 上 `rerank` `p50` 降 `14.0%`（`33.70 → 28.97 ms`），`generateAndMerge` `p50` 降 `18.3%`（`158.56 → 129.49 ms`），`ΔPeak` 降 `13.2 MiB`（`−27.1%`），3×65s `100% <= 60 ms`（[Mac 与真机报告](docs/zh-CN/ja/mac/mac-ja-v7-20m.md)）。桌面端 `200M` 继续沿用 [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6)。

### v6：假名直接生成

| 模型 | 目标 | 状态 |
| --- | --- | --- |
| `vimeml-ja-v6-20m` | iPhone，Core ML INT8 批量 KV | 2026-11-28 发布；在 Vime 中替换 V4.2，没有回退模型 |
| `vimeml-ja-v6-200m` | 桌面，PyTorch | 2026-11-28 发布到 Hugging Face `200m/`（revision `fb554807`） |

同一个模型从假名读音生成候选（受限 beam 16，前 10），与 AzooKey 前 20 合并，按 `gen_score + 1.6 × lm_score` 排序。在 `ime-kana-ja-v1` test 上（600 条，按预注册计划只打开一次），宽松 Top-1 v6-20m 为 88.00%，v6-200m 为 89.33%，V4.2 重排为 85.00%（p 分别为 0.0024 和 0.00095）；两个 v6 模型之间没有显著差别。iPhone 13 Pro 上每次按键的 AzooKey 重排列表都在 60 ms 内（p50 24.8 ms）；笔记本 GPU 上（CUDA graph + FP16）200M 完整流程 p50/p95 为 115/280 ms（[桌面延迟](docs/zh-CN/ja/reports/ja-v6-desktop-latency-20261128/report.md)）。详见[发布范围](docs/zh-CN/ja/release-ja-v6-plan.md)、[20M 确认](docs/zh-CN/ja/reports/ja-gen-confirmation-20261128/report.md)、[200M 确认](docs/zh-CN/ja/reports/ja-v6-200m-confirmation-20261128/report.md)、[Mac 与真机](docs/zh-CN/ja/reports/mac-20261128/ja-v6-20m.md)。

### V4.2

v6-20m 之前的部署版本是 V4.2 第 20 轮：INT8 block32 权重、FP32 计算、Core ML CPU_ONLY、iOS 18，包体 17.16 MB，替换了 V2.1 extend5 step40000。

固定 AzooKey 候选池上的精确 Top-1（Standard 标签经 AI 审核）：

| 模型 | Standard dev /728 | 固定 reference /725 | Legacy /500 | AJIMEE /200 |
| --- | ---: | ---: | ---: | ---: |
| V2.1 FP32 | 505 | 535 | 374 | 144 |
| V4.2 FP32 | **523** | 541 | 370 | 139 |
| V4.2 INT8（原部署） | 522 | — | 371 | 139 |
| V5 第 30 轮 | 514 | — | 365 | **145** |

V4.2 与 V2.1 差异不显著：预注册的 Standard v2 blind 上 598/729 对 576（作者簇 p = 0.0508，差一点达到阈值）。V3、V4-B、V4.1、V4.3、V5 和 WSD 实验均已完成，没有替换 V4.2；V5 验证 BPC 降 0.10，IME Top-1 不变。V4.4 测出 seed 噪声带（Standard 501–523），四 seed 集成在 blind 上达到 619。

详见[评测](docs/zh-CN/ja/evaluation.md)、[V4.2 训练](docs/zh-CN/ja/training/training-v42.md)、[V4.2 Core ML](docs/ja/reports/mac-20261020/v42-coreml.md)（英文）、[V4.4 消融](docs/zh-CN/ja/training/training-v44.md)、[确认评分结果](docs/zh-CN/ja/benchmarks/confirmation-v2-results-20261021.md)。

## 三语

| 模型 | 参数量 | 词表 | 中文 `r2` / Standard `full` | 日文 `kana` / `colloq` 宽松 | 英文 KSR | 发布 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `vimeml-multi-v1-200m` (`multi-200m-32k-kd`) | 202,670,976 | 32,768 | 57.38% / 94.60% | 89.67% / 90.33% | 64.72% | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |
| `vimeml-multi-v1-1b` (`multi-1b-32k`) | 1,041,855,232 | 32,768 | 61.39% / 94.81% | 89.17% / 91.83% | 67.05% | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |

两个发布版本共用 `Arch2Decoder` 架构（`context_length = 512`、32,768 词 SentencePiece Unigram、RoPE、4:1 GQA、逐头 QK-norm），在清理后的 FineWeb（`sample/100BT`）、FineWeb-2 `cmn_Hani` 与 `jpn_Jpan`、LCCC-base 及中/日联合读音样本上完成一遍混排训练（`163.35B` packed tokens）。`vimeml-multi-v1-1b` 通过十项预注册确认检验；`vimeml-multi-v1-200m` 通过 `11 / 12` 项检验，因不含豆瓣/MMChat/贴吧中文口语后训练而在中文口语拼音上低于单语 `vimeml-zh-v2-20m`（`40.51%` 对 `42.36%`，`p = 0.0140`），按记录在案的跨系列偏离协同发布。`multi-1b-48k` 保留为研发对照。

详见[三语方案](docs/zh-CN/multi/training/training-multi-v1-plan.md)、[开发集评测报告](docs/zh-CN/multi/reports/multi-v1-eval-20261206/report.md)、[桌面端发布范围](docs/zh-CN/multi/release-multi-v1-plan.md)、[确认报告](docs/zh-CN/multi/reports/multi-v1-confirmation-20261208/report.md)。

## 安装

Python ≥ 3.11。

```bash
python -m venv .venv
source .venv/bin/activate          # Windows：.venv\Scripts\Activate.ps1
python -m pip install -e .
```

`requirements.txt` 固定各平台版本；`requirements/` 下另有 Linux CUDA 训练（`cuda.txt`）、评测准备（`evaluation.txt`）和外部模型对照（`external-eval.txt`）的依赖。

运行已发布模型，直接用 Hugging Face 上的发布包即可：每个包自带源码和 `infer.py`（v2：`python infer.py --keys woxiangchifan --context 今天中午`）。源码仓库从本地 checkpoint 及其 manifest 运行。Core ML 转换和运行时核对需要 macOS。iOS 客户端在独立的 Vime 仓库维护。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/vimeml/` | 语料处理、分词、训练、评测和部署 |
| `scripts/` | 命令入口：按语言线分 `zh/`、`ja/`、`multi/`，共用的在 `common/`，其下再按子系统分 |
| `configs/` | 带版本的实验与数据配置，分 `zh/`、`ja/`、`multi/` |
| `requirements/` | 附加依赖 |
| `docs/` | 英文文档与按日期的实验记录，分 `zh/`、`ja/`、`multi/` |
| `docs/zh-CN/` | 中文文档；以中文注册的计划以中文版为准 |
| `examples/ios/` | Core ML 探针、SentencePiece 桥接、历史接入代码 |
| `templates/` | 产物交接模板 |
| `tests/` | 针对性测试 |
| `datasets/`、`artifacts/`、`outputs/`、`runs/`、`handoff/` | 本地、Git 忽略的数据、模型、结果和交接 |

## 许可

代码和发布权重采用 GPL-3.0-or-later，并依 GPLv3 第 7 条附加允许经 App Store 等应用商店分发（[LICENSE-EXCEPTION](LICENSE-EXCEPTION)）；2026-10-22 之前的发布采用 GPL-2.0-only。语料和第三方组件保留各自条款；打包模型的应用需要展示的归属见 [NOTICE.md](NOTICE.md)。[贡献约定](CONTRIBUTING.md)。
