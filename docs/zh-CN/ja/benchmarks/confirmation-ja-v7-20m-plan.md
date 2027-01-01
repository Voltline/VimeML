# `vimeml-ja-v7-20m` test 确认计划（预注册）

[English version](../../../ja/benchmarks/confirmation-ja-v7-20m-plan.md)

2027-01-01 起草。本计划和执行代码提交后才算注册；提交之前，`jv7_m8_d384_s1-c40` 不在 `ime-kana-ja-v1` 和 `ime-kana-ja-colloq-v1` 的 test 上运行。发布门槛的原则见 [v7 发布范围](../release-ja-v7-plan.md#发布门槛)，本计划给出具体的检验。

执行入口是 [confirm_ja_v7_20m.py](../../../../scripts/ja/benchmarks/confirm_ja_v7_20m.py)，所有固定项都写在 [ja_v7_20m_confirm.py](../../../../src/vimeml/benchmarks/ja_v7_20m_confirm.py) 中。搜索、合并和评分与 [v6-20m 确认](confirmation-ja-gen-plan.md)和 [v6-200m 确认](confirmation-ja-v6-200m-plan.md)完全相同（`kana_gen_ja.evaluate_arm`，常量取自 `ja_gen_confirm`）。

## 要回答的问题

`jv7_m8_d384_s1-c40` 是将移动端日文模型从 `tiny_gpt_zh13` MHA（`kvbatch-v4`）迁移至纯融合 MQA + `RoPE` + `QK-norm`（`tiny_gpt_zh_v3`，`kvbatch-v5` / `VML2`，0 `ShortConv`，无 `qkv_conv`，满秩共享输出头）后，经 Wave 1 开发集与 Mac / iPhone 13 Pro 真机配对验收选出的唯一首选候选（[训练记录](../training/training-ja-v7-20m-plan.md)、[Mac 与真机报告](../mac/mac-ja-v7-20m.md)）。本计划在 test 上回答：

- 它的 `ime-kana-ja-v1` test 宽松 Top-1 是否高于 V4.2 部署方式（AzooKey N-best 20 + V4.2 重排）？
- 它在 kana 和口语两个 test 上的宽松 Top-1 是否显著低于现网移动端 `vimeml-ja-v6-20m`（`colloq-c40`）？
- 它在 kana test 上的宽松 Top-1 是否显著高于 `vimeml-ja-v6-20m`？

## 模型

| 角色 | 模型 | checkpoint SHA256 |
| --- | --- | --- |
| 候选 | `vimeml-ja-v7-20m`：`jv7_m8_d384_s1-c40`（`configs/ja/v7_w1/c40-jv7_m8_d384_s1.toml`，8L `d=384` `Q=6/KV=1` `d_ff=960`，`16,326,016` 参数） | `d1f5b8c651c5b3395921b772e31c38e9015acf0437f10b1ed19c7805644bebd5` |
| 对照（H1） | V4.2 重排，用 v6-20m 确认 run-01 在两个 test 上写出的结果 | （V4.2 `0e83ea74…`，不重新运行） |
| 守门与 H2 | `vimeml-ja-v6-20m`（`colloq-c40`），用 v6-20m 确认 run-01 在两个 test 上写出的结果 | （`19b04ddfe0f98041ffe50511cab9d64d2f2a20b2918f5e78cc78c0768981d15f`，不重新运行） |

设置与 v6-20m / v6-200m 完全相同：分词器 `ja-unigram-12288`（`61d71460…`），候选索引 `b60c485d…`，按键位分桶的受限 beam 16，前 10，与 AzooKey N-best 20 合并后按 `gen + 1.6 × lm` 排序（自身分数），FP32，TF32 关。

**备选说明**：Wave 1 中零翻转次选 `jv7_m9_d384_s3` 不在本计划中打开 test；仅当 `jv7_m8_d384_s1` 未通过本计划闸门且另行立项批准时再评估。

**对照用 run-01 的逐条结果**：V4.2 和 c40 在 test 上不再重新运行。脚本核验 `outputs/benchmarks/ja-gen-confirmation/consumption.json` 仅有一次已完成的 `run-01`（发布 c40）、`summary.json` SHA256 与记录一致，且四个逐条文件重算后与 `summary.json` 表格完全相同。

## 测试集

与 v6-20m / v6-200m 确认相同，登记的 SHA256 不变：

- **`ime-kana-ja-v1` test**：600 条（WRIME 400 + JMultiWOZ 200，59 个作者 / 对话簇），候选池 manifest `b11df321…`。
- **`ime-kana-ja-colloq-v1` test**：600 条口语片段，候选池 manifest `667e12ce…`。

这是两个 test 的第三次打开（第一次 v6-20m 2026-11-28，第二次 v6-200m 2026-11-28），仅用于 `jv7_m8_d384_s1-c40`，只运行一次。

## 假设与判定

kana test 按作者 / 对话聚类做符号翻转检验；口语 test 按条目配对。双侧，α = 0.05。

**主假设 H1**：kana test，V4.2 重排 → `jv7`，宽松 Top-1，差值 > 0 且 p < 0.05。

**守门**（都要满足）：

1. kana test，`vimeml-ja-v6-20m` → `jv7`，宽松 Top-1，不出现差值 < 0 且 p < 0.05；
2. 口语 test，`vimeml-ja-v6-20m` → `jv7`，宽松 Top-1，同上。

**H2**（固定顺序，只在 H1 通过后检验，α = 0.05，仅作声明）：kana test，`vimeml-ja-v6-20m` → `jv7`，宽松 Top-1，差值 > 0 且 p < 0.05。

- **H1 通过且守门满足**：`jv7_m8_d384_s1-c40` 作为 `vimeml-ja-v7-20m` 发布至 `Voltline/vimeml-ja-v7`（`20m/`），用于替换移动端 `vimeml-ja-v6-20m` 并与中文 `v3` 统一收口至 `kvbatch-v5` / `VML2`。H2 不影响发布判定。
- **否则**：移动端维持 `vimeml-ja-v6-20m`，不发布 `jv7_m8_d384_s1-c40`。

## 执行

单 GPU，一个进程顺序完成，在已有 `outputs/benchmarks/ja-gen-confirmation/run-01` 的检出目录中运行。

1. 提交本计划与执行代码；脚本检查已提交且未修改，所有登记文件 SHA256 一致。
2. **预检**（仅开发集）：重新生成 kana 和口语开发集，宽松和严格 Top-1 命中数与 Wave 1 记录（kana `534 / 447`，口语 `539 / 457`）相差不超过 3 条，且无生成回退。不通过时不打开 test。
3. 写入 `outputs/benchmarks/ja-v7-20m-confirmation/consumption.json`，运行两个 test，写出 `summary.json`。只运行一次；技术故障在 `summary.json` 写出前中断时需先汇报再决定是否重跑。

报告仅公开汇总数字与题目 id，不公开 test 题目文本和候选。

## 局限

- 两个 test 已在 v6-20m 与 v6-200m 确认中使用两次；本计划在看到前两次结果和本候选开发集/真机结果后起草。
- 预检比较命中数（`±3`），不逐条比对开发集轨迹。
- 口语集读音为自动读音经 LLM 确认，未经人工审核。
