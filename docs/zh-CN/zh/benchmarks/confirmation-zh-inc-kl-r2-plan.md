# `inc-kl-r2` test 与 Standard blind 确认计划（替换 `rs-p05`，`vimeml-zh-v2-20m`）

2026-12-22 起草，在为 `inc-kl-r2` 打开任何 `test` 或 `blind` 之前提交（预注册）。本文是参考文本，英文版见 [docs/zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md](../../../zh/benchmarks/confirmation-zh-inc-kl-r2-plan.md)。

## 要回答的问题

[增量稳定化后训练计划](../training/training-zh-incremental-stability-plan.md)选出的 `inc-kl-r2`（`r2-kl-w15-lr12`，step 4,000）配合单分支共识滑窗解码（默认 `cons_s7`）能否取代现网 `rs-p05` 作为 `vimeml-zh-v2-20m`：

1. 在未见过的 `ime-pinyin-zh-colloq-v1-r2` test 上，在线滑窗逐键字符翻转（`Flip ≥1c`）是否较 `rs-p05` 显著下降？
2. 在线终局 Top-1、全量生成 Top-1（口语 r2、公开 r2、新词 B/o）以及 `ime-standard-zh-v1-r1` blind 全拼重排上，是否不出现显著退步，并保留新词复用相对 `colloq-c40` 的显著优势？

Mac 与 iPhone 13 Pro 真机验证已完成并全部通过门槛（[mac-zh-v2-20m-inc-kl-r2.md](../mac/mac-zh-v2-20m-inc-kl-r2.md)）。

## 比较对象与登记哈希

| 角色 | 模型 | SHA256 |
| --- | --- | --- |
| 候选 | `inc-kl-r2`（`r2-kl-w15-lr12`，step 4,000） | `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54` |
| 基线（现网） | `rs-p05` | `31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc` |
| 历史对照 | `colloq-c40` | `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027` |
| 重排基线 | `vimeml-tiny-zh-v1`（`12k-fresh-s1`） | `44c423a1e7cb0e32161afc94d6167cabb439a3d25fd9de6d1fbb150a927542d4` |
| 描述复现 | `inc-kl-r2-s2`（seed 2） | `a65b643f66b30b94fa8817509f62dd2b661b5d28ef8083887eb4ec7963786f80` |

其它登记文件：`outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json`（`6018542b…7630`）、`outputs/benchmarks/ime-pinyin-zh-v1/frozen-r2/manifest.json`（`1561cfbc…750e`）、`outputs/benchmarks/ime-pinyin-zh-newword-v1/frozen-r2/manifest.json`（`6084a42f…531c`）、`outputs/benchmarks/ime-standard-zh-v1/frozen-r1/manifest.json`（`6b9d0a66…b701`）、`artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference/manifest.json`（`e820574a…b287`）。

## 测试集说明（r2 第二次打开）

- `ime-pinyin-zh-colloq-v1-r2` test（797 句 / 4,710 输入）、`ime-pinyin-zh-v1-r2` test（564 句 / 3,372 输入）、`ime-pinyin-zh-newword-v1` test 版（B 156 簇 / 934 输入，o 157 簇 / 934 输入）曾于 2026-12-08 首次为 `rs-p05` 确认打开；本次为**第二次打开**，以当时确认上线的 `rs-p05` 作为新基线（按原计划规则）。
- `rs-p05` 与 `colloq-c40` 的全量 r2 test 逐条结果直接复用 `outputs/benchmarks/zh-newword-reuse-confirmation/run-01/` 下经 SHA256 锁定的文件。
- `ime-standard-zh-v1-r1` blind 全拼（1,445 条）使用当前代码与 `score_standard_ime_zh.py --blind-plan` 统一重打分比较。

## 假设与判定规则

全量生成与自重打分沿用 `mode = task, beam = 16, topk = 10, λ = 1.6, prior = self`。在线滑窗主配置为 `cons_s7`（`max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, hysteresis_eta = 0.6`）：基线 `rs-p05` 为 `rsp05_cons_s7`（`end_mode = eos`），候选 `inc-kl-r2` 为 `inc_kl_r2_cons_s7`（`end_mode = cont_or_eos, cont_id = 37, cont_bias = -0.6`）。

配对检验均为句子簇双侧符号翻转检验（20,000 次置换，α = 0.05）；Standard blind 采用精确双侧 McNemar 检验（α = 0.05）。

- **主假设 H1**：`ime-pinyin-zh-colloq-v1-r2` test（797 句 / 4,710 输入，严格按数据集顺序 1-to-1 对齐，不去重）在线 `cons_s7` 的逐键字符翻转数（`Flip ≥1c`），`net_flips < 0` 且 `p < 0.05`。
- **守门 1–6**（全部须满足）：
  1. `ime-pinyin-zh-colloq-v1-r2` test 在线 `cons_s7` 终局 Top-1 较 `rs-p05` 不出现显著下降；
  2. `ime-pinyin-zh-colloq-v1-r2` test 全量生成自重打分 Top-1 较 `rs-p05` 不出现显著下降；
  3. `ime-pinyin-zh-v1-r2` test 全量生成自重打分 Top-1 较 `rs-p05` 不出现显著下降；
  4. `ime-pinyin-zh-newword-v1` test 版 `B` 子集全量生成自重打分 Top-1 较 `rs-p05` 不出现显著下降，**且**较 `colloq-c40` 保持显著提升（`diff > 0` 且 `p < 0.05`）；
  5. `ime-pinyin-zh-newword-v1` test 版 `o` 子集全量生成自重打分 Top-1 较 `rs-p05` 不出现显著下降；
  6. `ime-standard-zh-v1-r1` blind 全拼重排 Top-1 较 `vimeml-tiny-zh-v1` 与 `rs-p05` 均不出现显著下降。

**判定**：H1 与守门 1–6 全部通过则允许以 `inc-kl-r2`（默认 `cons_s7_cb06`）替换 `rs-p05` 作为 `vimeml-zh-v2-20m` 并更新发布。

## 描述性指标（不作判定）

- `ime-pinyin-zh-colloq-v1-r2` test 上 `cons_s6` 配对（`rsp05_cons_s6` vs `inc_kl_r2_cons_s6`）及 `inc-kl-r2-s2`（`cons_s7`）；
- `inc-kl-r2-s2` 在三份 r2 test 及 Standard blind（`full`、`abbrev`）上的全量表现；
- `inc-kl-r2` 与 `inc-kl-r2-s2` 相对 `colloq-c40` 的配对表；
- `colloq-r2`、`public-r2` 的 `development` 全量汇总表。

## 预检与一次性执行规则

1. 脚本检查本计划及执行代码已提交且未修改，并校验全部登记文件的 SHA256；
2. 预检（不打开 `test` / `blind`）：确认 `CONT_ID == 37`，`src/vimeml/deployment/zh_inc_search.py` 逐键复现 `72/72` 增量轨迹与 `10/10` 退格用例，且重新生成的 `inc-kl-r2` 在 `newword-v1` development 与 `colloq-v1-r1` development 上相较判定 rows 翻转 ≤ 0.5%、`|ΔTop-1| ≤ 0.2 pt`；
3. 写入 `outputs/benchmarks/zh-inc-kl-r2-confirmation/consumption.json`，打开 `r2` test 与 Standard blind 并生成 `summary.json` 与 `descriptive.json`（只保存聚合数字与簇 id，不保存测试集句文本或候选文本）；
4. 只运行一次，禁止为改变结果重跑。

## 确认结果（2026-12-22，`run-01` 通过）

已于 `55cebc0` 执行一次并通过预检、H1 及守门 1–6（`summary.json` SHA256 `8b8cd2da…3e50`）：`colloq-r2` test 在线 `cons_s7` `Flip ≥1c` 由 `19,113`（`26.98%`）降至 `17,938`（`25.32%`，`net = −1,175`，`−1.66` pt，`p = 5.00e-05`），终局 Top-1 `39.19% → 39.94%`（`+0.74` pt，`p = 0.0504`）；全量 `colloq-r2`/`public-r2`/新词 `B`/`o` 与 `Standard blind`（`1,367/1,445 = 94.60%`）守门全部通过。完整表格与句簇 id 见[确认报告](../reports/zh-inc-kl-r2-confirmation-20261222/report.md)。
