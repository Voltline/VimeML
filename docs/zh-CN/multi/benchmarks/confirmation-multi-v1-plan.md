# `vimeml-multi-v1` 三语 `test` / `blind` 预注册确认计划

> [English version](../../../multi/benchmarks/confirmation-multi-v1-plan.md) · [发布范围](../release-multi-v1-plan.md) · [训练方案](../training/training-multi-v1-plan.md) · [文档索引](../../index.md)

本文件为 **`vimeml-multi-v1` 32K 桌面双模型**（`vimeml-multi-v1-1b` 与 `vimeml-multi-v1-200m`）在开启任何 `test` 或 `blind` 评测集前预注册的一次性确认协议。以中文版本为正式登记文本，按固定代码 `scripts/multi/benchmarks/confirm_multi_v1.py`（核心逻辑 `src/vimeml/benchmarks/multi_v1_confirm.py`）运行一次。

---

## 1. 候选模型与固定资产（SHA256）

### 候选检查点

| 角色 | 训练臂 | 模型路径 | `final.pt` SHA256 |
| --- | --- | --- | --- |
| **`1b` 候选** | `multi-1b-32k` | `artifacts/models/multi-1b-32k/final.pt` | `0a5d2228e3ad4d6d4abcdf99f4061c16d17a94f8797829d4ba859bd29d06f91e` |
| **`200m-kd` 主候选** | `multi-200m-32k-kd` | `artifacts/models/multi-200m-32k-kd/final.pt` | `ed0b9af1925c1386e0c222721def992ac786c6b90cf83223170912879ecafedd` |
| **`200m-ce` 回退与内部对照** | `multi-200m-32k` | `artifacts/models/multi-200m-32k/final.pt` | `086d762bb1129b89c00102f0137a11d9e5e0f2e4a0e1192b189ae23973db4870` |

### 共享词表、读音表与基线复用记录

- `multi-unigram-32768` 分词器：`artifacts/tokenizers/multi-v1/multi-unigram-32768/tokenizer.model`（`f723e6a5727b374a3acc3892943e124b5efd9c09c8c0a781a61a9e7c03dab17e`）
- 日文 32K 假名索引：`outputs/multi-v1/kana-index-v32768.json`（`9724d8aa6f9681c9f11aa6773b66a9dde399be7311ea0214eb3609d54ce3389d`）
- 中文拼音词典：`outputs/zh-readings/dict/vime_pinyin.dict.yaml`（`3a1654cd5ce20ecacd88046186c34ad87e748a494f7078f23c1ad15492eb0c8a`）
- 中文 `zh-v1` Standard 基线：`artifacts/models/tiny-zh13-12k-fresh-s1-d384-l9/final.pt`（`44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4`）及 `zh-unigram-12288/tokenizer.model`（`68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a`）；本次同程重测 Rime 池序与 `zh-v1` 的 `ime-standard-zh-v1-r1` `blind`，核对 `full` 命中数分别为 `1,045` 与 `1,355`（`1,445` 题）。
- 已完成 `zh-newword-reuse-confirmation/run-01`（`summary.json` SHA256 `064ff9bb2f330fa29a51c46ea177d518452ac0723a5004349271bbf24a0324a3`）：直接复用其验证一致的 `vimeml-zh-v2-20m`（`rs-p05`）与 `colloq-c40` 逐条行结果及完全相同的 `public-r2-test-contexts.jsonl`（`7f6a8fba9c6e5b4fd848a4560d84ebed2b583c5b70b4fed9983f82bb3dd87c9e`），不再重跑单语基线。
- 已完成 `ja-gen-confirmation/run-01`（`summary.json` SHA256 `b7e098bff3bf04af74934b857662ecb87882371238e320bdc7af9db32c6fb044`）与 `ja-v6-200m-confirmation/run-01`（`summary.json` SHA256 `8cfaa43b32a266641ead36937a601cce7bc4794b92ab58f15805b9e310be16ff`）：直接复用其验证一致的 `V4.2`、`ja-v6-20m`（`c40`）与 `ja-v6-200m` 逐条行结果。

---

## 2. 六份确认基准与解码设置

所有 `test` / `blind` 评测以 `FP32`（关闭 TF32）执行：中/日生成束宽 `beam = 16`、保留前 `topk = 10`、自重打分系数 `lambda = 1.6`；英文束宽 `beam = 16`；统计检验统一采用双侧 `α = 0.05`、`20,000` 次簇符号翻转检验（cluster sign-flip）。

1. **`ime-pinyin-zh-v1-r2`**（`test`，`3,372` 条输入，句子簇，`outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2/manifest.json` SHA256 `1561cfbcbd2f858e886a3e67a400a84d78a3ef4e4412cdf27b2ce727ff17750e`）
2. **`ime-pinyin-zh-colloq-v1-r2`**（`test`，`4,710` 条输入，句子簇，`outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json` SHA256 `6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630`）
3. **`ime-standard-zh-v1-r1`**（`blind`，`full` `1,445` 题 + `abbrev` `971` 题，对话簇，`outputs/benchmarks/ime-standard-zh-v1/frozen-r1/manifest.json` SHA256 `6b9d0a66aa46446a330301b00462c8e63b2f4ea63aa6d0a75ede47ef6a7bb701`）
4. **`ime-kana-ja-v1`**（`test`，`600` 题、`59` 作者/对话簇，宽松与严格 Top-1）
5. **`ime-kana-ja-colloq-v1`**（`test`，`600` 题、逐题独立，宽松与严格 Top-1）
6. **`ime-en-v1`**（`test`，`400` 题：`200` 网页 + `200` 口语，按 `host` 聚簇检验省键字数差 `saved_chars` 与 `KSR`，`outputs/benchmarks/ime-en-v1/manifest.json` SHA256 `f525f538ab76139ae3755abf3e8b4b2e72ccec808bba315defd188ea818cdb26`，`test/evaluation_items.json` SHA256 `2724091e374421b72120c56a2aa8e41a6524ed82ecf9e3c0128a376c6f3e74af`）

---

## 3. 打开 `test` / `blind` 前的开发集预检门槛

先对 `1b` 与 `200m-kd` 运行三项开发集复现检查；任一项不满足即停机退出，不写入 `consumption.json` 且不打开任何 `test` / `blind` 集：

| 检查项 | 协议与基准 | `1b` 已登记值 | `200m-kd` 已登记值 | 容差与要求 |
| --- | --- | ---: | ---: | --- |
| 中文重排预检 | `ime-standard-zh-v1-r1` `development` `full` | `1,386` | `1,388` | `±2` 题且 `fallbacks == 0` |
| 日文假名预检 | `ime-kana-ja-v1` `development`（宽松 / 精确） | `546` / `450` | `537` / `437` | `±3` 题且 `fallbacks == 0` |
| 英文省键预检 | `ime-en-v1` `development`（`KSR`） | `67.15%` | `61.84%` | `±0.05` 个百分点 |

---

## 4. 判定规则（`1b` 与 `200m` 独立判定，共用同一单次运行）

记 `significant_gain`: `diff > 0 and p < 0.05`；`no_significant_drop`: `not (diff < 0 and p < 0.05)`。

### A. `vimeml-multi-v1-1b`（`multi-1b-32k`）

- **三项主假设（须全部通过 `significant_gain`）**：
  1. `h1_zh_pinyin`：`ime-pinyin-zh-v1-r2` `test` 自重打分 Top-1 显著高于 `200m-ce`；
  2. `h1_ja_kana_vs_v42`：`ime-kana-ja-v1` `test` 合并宽松 Top-1 显著高于 `V4.2`；
  3. `h1_en_ksr`：`ime-en-v1` `test` 省键字数 `saved_chars` 显著高于 `200m-ce`。
- **七项守门（须全部通过 `no_significant_drop`）**：
  1. `guard_zh_public_vs_zh_v2_20m`：`ime-pinyin-zh-v1-r2` `test` 不低于 `vimeml-zh-v2-20m`（`rs-p05`）；
  2. `guard_zh_colloq_vs_zh_v2_20m`：`ime-pinyin-zh-colloq-v1-r2` `test` 不低于 `vimeml-zh-v2-20m`（`rs-p05`）；
  3. `guard_zh_standard_vs_zh_v1`：`ime-standard-zh-v1-r1` `blind full` 不低于 `zh-v1`；
  4. `guard_ja_kana_vs_ja_v6_20m`：`ime-kana-ja-v1` `test` 宽松 Top-1 不低于 `ja-v6-20m`（`c40`）；
  5. `guard_ja_colloq_vs_ja_v6_20m`：`ime-kana-ja-colloq-v1` `test` 宽松 Top-1 不低于 `ja-v6-20m`（`c40`）；
  6. `guard_ja_kana_vs_200m_ce`：`ime-kana-ja-v1` `test` 宽松 Top-1 不低于 `200m-ce`；
  7. `guard_ja_colloq_vs_200m_ce`：`ime-kana-ja-colloq-v1` `test` 宽松 Top-1 不低于 `200m-ce`。
- **次级结论检验（仅当 `passed_1b == true` 时启用，仅决定对外表述）**：`h2_zh_public_over_zh_v2_20m`、`h2_zh_colloq_over_zh_v2_20m`、`h2_ja_kana_over_200m_ce`、`h2_ja_kana_over_ja_v6_200m`。

### B. `vimeml-multi-v1-200m`（主选 `200m-kd`，回退 `200m-ce`）

对任意 200M 候选臂 `M`，定义 **7 项外部守门**：
1. `ime-pinyin-zh-v1-r2` `test` 不低于 `rs-p05`；
2. `ime-pinyin-zh-colloq-v1-r2` `test` 不低于 `rs-p05`；
3. `ime-standard-zh-v1-r1` `blind full` 不低于 `zh-v1`；
4. `ime-kana-ja-v1` `test` 宽松 Top-1 显著高于 `V4.2`；
5. `ime-kana-ja-v1` `test` 宽松 Top-1 不低于 `c40`；
6. `ime-kana-ja-colloq-v1` `test` 宽松 Top-1 不低于 `c40`；
7. `ime-en-v1` `test` 的 `KSR >= 50.0%` 且相对全零基线省键显著高于 0（`p < 0.05`）。

- **`200m-kd` 附加 5 项蒸馏一致性守门（相对 `200m-ce` 均 `no_significant_drop`）**：`kd_zh_public`、`kd_zh_colloq`、`kd_ja_kana`、`kd_ja_colloq`、`kd_en_ksr`。次级结论：`h2_kd_zh_public_gain`（显著高于 `200m-ce`）。
- **最终选型**：若 `200m-kd` 同时满足全部 7 项外部守门与 5 项蒸馏守门，发布 `multi-200m-32k-kd`；否则若 `200m-ce` 满足全部 7 项外部守门，自动回退发布 `multi-200m-32k`；否则 `200m` 不发布。

---

## 5. 单次运行约束

运行记录写入 `outputs/benchmarks/multi-v1-confirmation/consumption.json`。若写入 `summary.json` 前因技术故障中断，必须停下分析后再决定；一旦 `consumption.json` 标记 `status = "finished"`，脚本将永久拒绝重复执行本确认计划。

---

## 6. 执行结果记录（`run-01`，2026-12-08）

- **消耗台账状态**：`finished`（`opened_head = cbb977d1fbbf76546f8354254b688bfa061f5dbf`；全量推理完成后仅经 `443250f05257b541ec586603e28d375eb4ed9277` 修复分片合并合账逻辑，未重跑任何推理；`summary_sha256 = 39756f1d7f8bc2497432434efccb89486ce5918648a19bece916cde9ac8bb41b`）。
- **判定与偏差**：`passed_1b = true`（`ships_1b = "multi-1b-32k"`，`10 / 10` 通过）；`200m-kd` 通过 `11 / 12` 项检查及全部 `5 / 5` 蒸馏一致性守门，仅跨系列中文口语 `zh_colloq_not_below_zh_v2_20m` 未过（`40.51%` 对 `42.36%`，`-1.85` pt，`p = 0.0140`，`passed_200m = false`），经批准作为记录偏差随 `1b/` 一并发布于 `Voltline/vimeml-multi-v1`。完整数据见[确认报告](../reports/multi-v1-confirmation-20261208/report.md)。
