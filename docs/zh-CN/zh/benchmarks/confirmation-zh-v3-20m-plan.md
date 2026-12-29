# `vimeml-zh-v3-20m`（`w6_m9_d384_s2`）test 与 Standard blind 确认计划

2026-12-29 起草，在为 `w6_m9_d384_s2` 打开任何 `test` 或 `blind` 之前提交（预注册）。本文是参考文本，英文版见 [docs/zh/benchmarks/confirmation-zh-v3-20m-plan.md](../../../zh/benchmarks/confirmation-zh-v3-20m-plan.md)。

## 要回答的问题

[Wave 6 纯融合 MQA 架构演进](../training/training-zh-v3-20m-plan.md)选出的 `w6_m9_d384_s2`（9L `d=384` `Q=6/KV=1` `d_ff=960` `RoPE + QK-norm`，`17,776,896` 参数，0 `ShortConv`）配默认门控策略 `s7_b12_g4`（并同测 `cons_s7`）能否作为 `vimeml-zh-v3-20m` 取代现网 `vimeml-zh-v2-20m`（`inc-kl-r2`）：

1. 在未见过的 `ime-pinyin-zh-colloq-v1-r2` test 上，同策略 `cons_s7` 与默认门控策略 `s7_b12_g4` 的逐键字符翻转（`Flip ≥1c`）是否仍较稳定化前基线 `rs-p05`（`cons_s7`）显著下降？
2. 在同策略 `cons_s7`、默认门控策略 `s7_b12_g4`、全量生成（口语 `r2`、公开 `r2`、新词 `B/o`）及 `ime-standard-zh-v1-r1` blind 全拼重排上，是否不出现显著退步，且保持新词复用相对 `colloq-c40` 的显著优势？

Mac 与 iPhone 13 Pro 真机 5 项验收已完成并全部通过（[mac-zh-v3-20m.md](../mac/mac-zh-v3-20m.md)）。

## 比较对象与登记哈希

| 角色 | 模型 | SHA256 |
| --- | --- | --- |
| 候选 | `w6_m9_d384_s2-inc`（`vimeml-zh-v3-20m`） | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |
| 现网基线 | `inc-kl-r2`（`vimeml-zh-v2-20m`） | `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54` |
| 稳定化前基线 | `rs-p05` | `31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc` |
| 历史对照 | `colloq-c40` | `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027` |
| 重排基线 | `vimeml-tiny-zh-v1`（`12k-fresh-s1`） | `44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4` |
| 描述复现 | `w6_m9_d384_s1-inc`（seed 1） | `b9aa83c0ba64af4d4ba44936fa7cea3490c812f0c7049b0f563bcff9f812ab46` |

发布推理包：`artifacts/releases/vimeml-zh-v3-20m/inference/manifest.json`（`828efcab…82ed2`）、`weights.pt`（`0a44cdfd…66c3`）、`config.json`（`561d7ca7…451a`）。黄金增量夹具：`outputs/vime-fixtures/zh-incremental-v3-20m-w6_m9_d384_s2/`（`meta.json` `cae54477…9482`、`trajectories.jsonl` `08c1539a…dcd7`、`backspace_cases.jsonl` `c32ee357…66b7`）。

## 测试集说明（`r2` 第三次打开）

- `ime-pinyin-zh-colloq-v1-r2` test（`797` 句 / `4,710` 输入）、`ime-pinyin-zh-v1-r2` test（`564` 句 / `3,372` 输入）、`ime-pinyin-zh-newword-v1` test 版（`B` `156` 簇 / `934` 输入，`o` `157` 簇 / `934` 输入）曾于 2026-12-08（`rs-p05`）与 2026-12-22（`inc-kl-r2`）打开；本次为**第三次打开**，用于第三代移动端架构换代确认。
- 直接复用 `outputs/benchmarks/zh-inc-kl-r2-confirmation/run-01/`（`summary.json` `8b8cd2da…3e50`）与 `outputs/benchmarks/zh-newword-reuse-confirmation/run-01/` 下经 SHA256 锁定的 `inc-kl-r2`、`rs-p05`、`colloq-c40` 逐条结果。
- `ime-standard-zh-v1-r1` blind 全拼（`1,445` 条）使用当前代码与 `score_standard_ime_zh.py --blind-plan` 统一重打分比较。

## 假设与判定规则

全量生成与自重打分沿用 `mode = task, beam = 16, topk = 10, λ = 1.6, prior = self`。在线滑窗参数：`cont_id = 37, cont_bias = -0.6, max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, hysteresis_eta = 0.6`；`v3_cons_s7` 为 `beam = 16`，默认部署策略 `v3_s7_b12_g4` 为 `beam = 12, rescore_top_k = 4, rescore_skip_margin = 3.5`。

配对检验均为句子簇双侧符号翻转检验（`20,000` 次置换，`α = 0.05`）；`Standard blind` 采用精确双侧 McNemar 检验（`α = 0.05`）。

- **主假设 H1**（两项均须满足）：在 `ime-pinyin-zh-colloq-v1-r2` test 上，`w6_m9_d384_s2` 的 `v3_cons_s7` **与** `v3_s7_b12_g4` 相对 `rs-p05`（`cons_s7`）的 `Flip ≥1c` 均满足 `net_flips < 0` 且 `p < 0.05`。
- **守门 1–7**（全部须满足）：
  1. `colloq-r2` test 在线同策略 `v3_cons_s7` 相对 `inc-kl-r2`（`cons_s7`）：Top-1 无显著下降，**且** `Flip ≥1c` 无显著升高；
  2. `colloq-r2` test 在线默认门控策略 `v3_s7_b12_g4`：相对 `rs-p05`（`cons_s7`）Top-1 无显著下降，**且**相对 `inc-kl-r2`（`cons_s7`，`beam = 16`）的 Top-1 差值 `>= -1.5` 个百分点（预注册门控非劣界值）；
  3. `colloq-r2` test 全量生成自重打分 Top-1 较 `inc-kl-r2` 无显著下降；
  4. `public-r2` test 全量生成自重打分 Top-1 较 `inc-kl-r2` 无显著下降；
  5. `newword` test `B` 子集全量生成自重打分 Top-1 较 `inc-kl-r2` 无显著下降，**且**较 `colloq-c40` 保持显著提升（`diff > 0` 且 `p < 0.05`）；
  6. `newword` test `o` 子集全量生成自重打分 Top-1 较 `inc-kl-r2` 无显著下降；
  7. `Standard blind` 全拼重排 Top-1 较 `vimeml-tiny-zh-v1` 与 `inc-kl-r2` 均无显著下降。

**判定**：H1 与守门 1–7 全部通过，则允许将 `w6_m9_d384_s2`（默认 `s7_b12_g4`）作为 `vimeml-zh-v3-20m` 发布至 `Voltline/vimeml-zh-v3` 并合入 `Vime`。

## 描述性指标（不作判定）

- `w6_m9_d384_s2` 的 `v3_cons_s6`、`v3_s6_b12_g4` 及 `w6_m9_d384_s1` 的 `v3_cons_s7`、`v3_s7_b12_g4` 在线表现与全量 `r2 test` / `Standard blind`；
- `Standard blind` 简拼轨（`964` 条）以及 `colloq-r2` / `public-r2` `development` 汇总表。

## 预检与一次性执行规则

1. 检查计划与执行代码已提交且未修改，校验全部登记文件 SHA256；
2. 预检（不打开 `test` / `blind`）：确认 `CONT_ID == 37`，`zh_inc_search.py` 复现 `144/144` 条 `v3` 轨迹与 `20/20` 个退格用例，且重新生成的 `w6_m9_d384_s2` 在 `newword-v1` 与 `colloq-v1-r1` development 上相较判定 rows 翻转 ≤ `0.5%`、`|ΔTop-1| ≤ 0.2 pt`；
3. 写入 `outputs/benchmarks/zh-v3-20m-confirmation/consumption.json`，打开 `r2 test` 与 `Standard blind` 并输出仅含聚合数字与簇 id 的 `summary.json`、`descriptive.json`；只运行一次，禁止为改变结果重跑。

## 确认结果（2026-12-29，`run-01`）

详见[确认报告](../reports/zh-v3-20m-confirmation-20261229/report.md)（`summary.json` SHA256 `ae357924…62323`，`descriptive.json` SHA256 `84f0954d…20803`）：**`12 / 13` 项通过**（同策略 `v3_cons_s7` 与全量/Standard blind 相关的 `10 / 10` 项全部通过；门控 `v3_s7_b12_g4` 专项 `2 / 3` 通过），唯一未过项为守门 2b（`v3_s7_b12_g4` vs `inc-kl-r2` `cons_s7` 在线 Top-1 `−1.5287` pt，超出预注册 `−1.50` pt 非劣界值 `0.0287` pt，`p = 0.0125`），因此严格 `decision.passed = false`。`r2` test 现记为已打开 3 次。
