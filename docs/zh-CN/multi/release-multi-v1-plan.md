# `vimeml-multi-v1` 桌面端发布范围

> [English version](../../multi/release-multi-v1-plan.md) · [训练方案](training/training-multi-v1-plan.md) · [开发集评测报告](reports/multi-v1-eval-20261206/report.md) · [test / blind 确认计划](benchmarks/confirmation-multi-v1-plan.md) · [文档索引](../index.md)

本文件在打开任何 `test` 或 `blind` 集之前登记 **`vimeml-multi-v1`** 桌面端发布的范围、选型边界、通过门禁及最终制品目录契约。

---

## 1. 发布选型与范围

基于统一开发集评测（[报告](reports/multi-v1-eval-20261206/report.md)），桌面发布采用 **32K Unigram 词表（`32,768` 词条，`multi-unigram-32768`）双规模桌面 PyTorch 套件**：

| 发布模型 | HF 目录 | 候选训练臂 | `final.pt` SHA256 | 说明 |
| --- | --- | --- | --- | --- |
| **`vimeml-multi-v1-1b`** | `1b/` | `multi-1b-32k`（1,041,855,232 参数） | `0a5d2228e3ad4d6d4abcdf99f4061c16d17a94f8797829d4ba859bd29d06f91e` | 32K 1B 主桌面模型 |
| **`vimeml-multi-v1-200m`** | `200m/` | 主选 `multi-200m-32k-kd`（202,670,976 参数）<br>回退 `multi-200m-32k` | `ed0b9af1925c1386e0c222721def992ac786c6b90cf83223170912879ecafedd`<br>`086d762bb1129b89c00102f0137a11d9e5e0f2e4a0e1192b189ae23973db4870` | 优先发布 1B→200M 在线蒸馏臂；若任何日/英蒸馏一致性守门显著回落而纯 CE 基线全过外部守门，则自动回退发布 `multi-200m-32k` |

- **研发归档臂（不纳入本发布）**：`multi-1b-48k`（`49,152` 词表）虽在日文不依赖 AzooKey 独立生成与英文 BPC 上微优，但中文 `zh_pinyin` 重打分在开发集较 32K 低 `0.96` 个百分点且词表投影计算增加约 `50%`，保留作研发对比，不进入本轮 `Voltline/vimeml-multi-v1` 发布。
- **目标平台与合规边界**：两模型均为**桌面端 PyTorch 模型**（导出 FP32 `model.pt` 推理权重包）；不包含 Core ML 端侧包，豁免 20M 手机端侧合规与真机测量门槛。与 `vimeml-zh-v2-800m` 一致，本发布不在门禁内做本地桌面端推理延迟测量；桌面端 FP32 / CUDA graph 实测延后按需补充记录。

---

## 2. 发布门禁

在上传至 Hugging Face 仓库 `Voltline/vimeml-multi-v1` 之前，必须满足以下全部条件：

1. **三语开发集补齐与预检**：补齐 `ime-pinyin-zh-colloq-v1`（r1/r2）及 `ime-pinyin-zh-v1`（r2）开发集、以及 `ime-predict-zh-v1`（开发集 A–D 轨）评估；确认预检复现已登记开发集结果且 0 搜索回退。
2. **一次性三语 `test` / `blind` 确认通过**：按[确认计划](benchmarks/confirmation-multi-v1-plan.md)一次性打开 6 份封存评测集，确认 `passed_1b == true` 与 `passed_200m == true`。
3. **零漂移 FP32 推理包验证**：通过 `export_multi_desktop_bundle.py` 导出 `1b/inference/` 与 `200m/inference/`，在中文、日文、英文 3 条批输入上校验导出包与训练 `final.pt` 前向 logits 的 `max_abs_diff == 0.0`。
4. **独立打包、校验与脱敏扫描**：由 `build_hf_release_multi_v1.py` 生成完整 `vimeml_hf_release_v1` 目录，`verify_release.py --hashes` 与防泄漏目录扫描全过，`infer.py` 三语命令行冒烟通过。

---

## 3. Hugging Face 仓库布局（`Voltline/vimeml-multi-v1`）

```text
1b/inference/{model.pt, tokenizer.model, manifest.json}
1b/evaluation/summary.json
200m/inference/{model.pt, tokenizer.model, manifest.json}
200m/evaluation/summary.json
readings/{vime_pinyin.dict.yaml, kana-index.json}
source/
.gitattributes
LICENSE
LICENSE-EXCEPTION
NOTICE.md
README.md
infer.py
verify_release.py
RELEASE.json
SHA256SUMS.txt
```

- **确认记录与发布修订号**：已完成第 2 阶段一次性 `test` / `blind` 确认（`run-01`，见[确认报告](reports/multi-v1-confirmation-20261208/report.md)，`summary_sha256` `39756f1d7f8bc2497432434efccb89486ce5918648a19bece916cde9ac8bb41b`）：`vimeml-multi-v1-1b`（`multi-1b-32k`）十项检验全部通过；`vimeml-multi-v1-200m`（`multi-200m-32k-kd`）通过 `11 / 12` 项检查（包括 `5 / 5` 蒸馏一致性守门与英文 KSR `+1.22` pt 显著增益），因未纳入豆瓣/MMChat/贴吧中文口语后训练而在中文口语 `r2` 上低于专精中文 `vimeml-zh-v2-20m`（`40.51%` 对 `42.36%`，`-1.85` pt，`p = 0.0140`），已按批准的跨系列偏离随 `1b/` 一并发布至 `Voltline/vimeml-multi-v1`（2026-12-08，`source_commit` `c1bb291`，Hugging Face 修订号 `ed31a155` / `ed31a155b954d7b9e8fc5afaf258404875bd5566`）。
