# vimeml-ja-v6 桌面延迟（Windows PyTorch）

[English version](../../../../ja/reports/ja-v6-desktop-latency-20261128/report.md)

2026-11-28。[v6 发布范围](../../release-ja-v6-plan.md)的第 4 项门槛：`vimeml-ja-v6-200m` 在 Windows PyTorch 上的桌面延迟，测法与[中文 v2 桌面模型](../../../zh/reports/zh-desktop-latency-20261118/report.md)相同。`vimeml-ja-v6-20m`（c40）一并测量。桌面模型不做 Mac INT8 测试。

**结论**：CUDA graph + FP16 下，200M 显示重排后的 AzooKey 列表用时 19 / 31 ms（p50 / p95），带生成的完整流程 115 / 280 ms。FP16 与 FP32 在全部 600 条上显示的 top 1 相同。200M 需要 GPU：CPU 上完整流程 2.0 / 4.2 s。

## 设置

- **机器**：Windows 笔记本，RTX 5060 Laptop GPU，Intel CPU，torch 8 线程；Python 3.13.5，PyTorch 2.10.0+cu128；关闭 TF32。
- **模型**：200M FP32 桌面推理包（`artifacts/releases/vimeml-ja-v6-200m/inference`，logits 与 checkpoint `47721ddd…` 完全一致）和 c40 checkpoint（`19b04ddf…`）。
- **输入**：`ime-kana-ja-v1` 开发集全部 600 条（完整读音，左侧上下文取条目自带的）；CPU 只测每 6 条取 1 条（100 条）。前 5 条预热不计入。
- **脚本**：[latency_ja.py](../../../../../scripts/ja/benchmarks/latency_ja.py)（commit `ecdccd8`）。每条在设备同步下计时：
  - **重排**：AzooKey N-best 20 用 `gen_score` 和 `lm_score` 打分，按 `gen + 1.6 × lm` 排序。这是客户端每次按键显示的列表。
  - **完整流程**：约束束搜索 beam 16（取前 10），与 AzooKey 20 取并集，同样打分排序。这是客户端停顿后合并进来的列表。并集平均 20.2 个候选：生成的文本大多已在 AzooKey 列表里。
- **后端**：eager FP32；CUDA graph 解码（`zh_torch_graph.GraphBackend`，批 16，缓存宽度 32/64/128）分 FP32 和 FP16。FP16 转换的是权重，打分也用它。graph 捕获在加载时做一次，用时 1.1–2.1 s，不计入。
- 所有组都在机器空闲时重跑过，下表取自这次。第一次运行与同机其他工作重叠，部分 p95 偏高，精度完全相同。

## 结果（ms，p50 / p95）

| 模型 | 后端 | 重排 | 完整流程 | 完整流程分项（p50）：搜索模型 / 搜索 Python / 打分 |
| --- | --- | --- | --- | --- |
| 200M | **graph FP16** | **19 / 31** | **115 / 280** | 82 / 10 / 22 |
| 200M | graph FP32 | 42 / 96 | 254 / 589 | 176 / 12 / 62 |
| 200M | eager FP32 | 45 / 100 | 298 / 643 | 217 / 11 / 65 |
| 200M | CPU 8 线程 FP32 | 453 / 1,262 | 2,048 / 4,243 | 1,210 / 30 / 770 |
| c40 | **graph FP16** | **13 / 16** | **50 / 94** | 27 / 8 / 14 |
| c40 | graph FP32 | 12 / 17 | 55 / 121 | 33 / 8 / 14 |
| c40 | eager FP32 | 11 / 16 | 149 / 310 | 129 / 8 / 13 |
| c40 | CPU 8 线程 FP32 | 61 / 166 | 363 / 731 | 251 / 9 / 102 |

按答案长度分的完整流程（graph FP16）：

| 模型 | 4–10 字（176） | 11–20 字（215） | 21–40 字（209） |
| --- | --- | --- | --- |
| 200M | 70 / 98 | 110 / 174 | 199 / 330 |
| c40 | 35 / 45 | 48 / 63 | 74 / 110 |

- **逐键重排**：200M graph FP16 在 600 / 600 条上都在 60 ms 内（最大 50 ms）；FP32 为 462 / 600。c40 在所有 GPU 后端上每条都在 60 ms 内。
- **完整流程**：搜索的解码步占大头，随读音长度增长。200M 每步都要读一遍全部权重，所以 FP16 让它减半（graph FP32 254 → FP16 115 ms）；只用 graph 省得不多（eager 298 → graph 254）。20M 主要靠 graph（eager 149 → graph 55），FP16 再省一点。
- 作为参照，中文 v2-200m 在同一台机器上（graph FP16，搜索加重打分）为 83 / 205 ms。日文完整流程要给约 20 个候选的并集打两次分（`gen_score` 和 `lm_score`），打分占 p50 中的 22 ms。

## 各后端精度

| 模型 | 后端 | 重排宽松 / 严格 Top-1 | 完整流程宽松 / 严格 Top-1 | 搜索回退 |
| --- | --- | --- | --- | --- |
| 200M | graph FP16、graph FP32、eager FP32 | 530 / 424 | 536 / 433 | 0 |
| c40 | graph FP16、graph FP32、eager FP32 | 525 / 432 | 529 / 440 | 0 |

- FP16 对 FP32（graph 与 eager）：两个模型两种列表显示的 top 1 在 600 / 600 条上都相同。
- 对照已判定的开发集结果：c40 的 529 / 440 与 3.3 判定行完全一致。200M 宽松 536 与 2.2 判定结果一致，严格为 433（判定 432）。它显示的 top 1 与确认预检行（FP32，训练用 GPU）在 599 / 600 条上一致；唯一的差异（`wrime-0104`）在本机 eager FP32 下同样出现，来自 GPU 差异，与 FP16 和 graph 无关。

## 发布

- 第 4 项门槛满足：`vimeml-ja-v6-200m` 已有 Windows PyTorch 桌面延迟。桌面配置为 CUDA graph + FP16。
- 同日发布到 `Voltline/vimeml-ja-v6` 的 `200m/`（FP32 推理包和评测汇总，revision `fb554807`）。
