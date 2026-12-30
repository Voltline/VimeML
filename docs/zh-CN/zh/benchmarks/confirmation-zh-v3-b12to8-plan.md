# `vimeml-zh-v3-20m` 衰减束策略 `v3_s7_b12to8_g4` 确认计划

2026-12-30 起草，在打开 `ime-pinyin-zh-colloq-v1-r2` `test` 之前提交（预注册，中文为注册文本）。英文译本见 [docs/zh/benchmarks/confirmation-zh-v3-b12to8-plan.md](../../../zh/benchmarks/confirmation-zh-v3-b12to8-plan.md)。

## 问题

在已发布的 `vimeml-zh-v3-20m`（`w6_m9_d384_s2`，9L `d=384`，`Q=6/KV=1`，`d_ff=960`，满秩 tied head，`17,776,896` 参数，权重完全冻结）下，用免重训衰减束策略 **`v3_s7_b12to8_g4`**（`beam = 12`，首个扩展位置之后收缩为 `tail_beam = 8`，`rescore_top_k = 4`，`rescore_skip_margin = 3.5`）替换现网默认 **`v3_s7_b12_g4`**（`beam = 12`，`tail_beam = 0`）：

1. 在未见 `ime-pinyin-zh-colloq-v1-r2` `test` 上，是否保持解码行数显著下降（`mean_rows_key` 降幅 `>= 20.0%`）并继续显著降低相对稳定性前基线 `rs-p05`（`cons_s7`）的逐键翻转率（`Flip ≥1c`）？
2. 相对现网 `v3_s7_b12_g4` 与 `rs-p05`（`cons_s7`），终局 Top-1 与 `Flip ≥1c` 是否无显著回退，且相对 `v3_s7_b12_g4` 的 Top-1 点估计差满足 `diff >= -0.50` 个百分点？

`iPhone 13 Pro` 与 `Mac Core ML` 配对复核结果见 [mac-zh-v3-20m.md](../mac/mac-zh-v3-20m.md)（`rows/key` `76.6 -> 56.0`，`e2e p50/p95` `65.2/114.4 -> 63.4/111.7 ms`，240 题 `f150` `122 -> 120/240`，`p = 0.500`，退格 `20/20`）。

## 登记身份

| 角色 | 文件 / 模型 | SHA256 |
| --- | --- | --- |
| 冻结线上权重 | `w6_m9_d384_s2-inc`（`vimeml-zh-v3-20m`） | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |
| 描述性种子 1 | `w6_m9_d384_s1-inc` | `b9aa83c0ba64af4d4ba44936fa7cea3490c812f0c7049b0f563bcff9f812ab46` |
| 推理包清单 | `artifacts/releases/vimeml-zh-v3-20m/inference/manifest.json` | `828efcab4ba0495760995b80488cabb5ec498f9012c4296533f75d7207a82ed2` |
| 推理包权重 / 配置 | `weights.pt` / `config.json` | `0a44cdfd4e68f9eb284bceea3548fe68d9d9e2beab92ef4db24273ffd5f766c3` / `561d7ca7864831fd76a5fd7c966446d0e85f77dd0bfa2d7880a5ad9d4b8b451a` |
| 黄金增量固件 | `outputs/vime-fixtures/zh-incremental-v3-20m-w6_m9_d384_s2/`（`meta.json` / `trajectories.jsonl` / `backspace_cases.jsonl`） | `cae544770648514318ebbe327cb876973174c699506b1d33a2531eb451089482` / `08c1539abd9e08d0bd1c7f7f0a29de40730f08de63403d867a2ff77a6950dcd7` / `c32ee3571e63ce19a50f444b4bb57bbfd2f057edfc35bdd6496990c4125e66b7` |
| 分词器 / 读音表 | `artifacts/tokenizers/...` / `readings` | 沿用 `zh-v3-20m-confirmation` 登记 SHA256 |
| `colloq-r2` 冻结集 | `outputs/benchmarks/ime-pinyin-zh-colloq-v1/frozen-r2/manifest.json` / `test-contexts.jsonl` | `6018542bc5862d4df8be9e98f1790b70828e5611368900b9098b86d6dac97630` / `db72f0514bf9d9c3f03486971a1977d54d10f112b55cc27ab110799fdaf8414c` |
| 复用第 3 次打开汇总 | `outputs/benchmarks/zh-v3-20m-confirmation/run-01/summary.json` | `ae35792452a04fb9297f4121dd8bd9ca7ba079229835fe20a085c788d5c62323` |
| 复用 `v3-s2` `v3_s7_b12_g4` | `online-v3-s2-s7-b12-g4-colloq-r2-test/rows.jsonl` | `7abe1462099df6d4e4647e51dba850d5aa0b40a2701719c70354138f01cf29b6` |
| 复用 `v3-s2` `v3_cons_s7` | `online-v3-s2-cons-s7-colloq-r2-test/rows.jsonl` | `6c09d4e50cea50ffe00dbba6ca2a0882c2e18eb5ee26d8d18f7d31b79001c8e4` |
| 复用 `v3-s1` `v3_s7_b12_g4` | `online-v3-s1-s7-b12-g4-colloq-r2-test/rows.jsonl` | `3540a14ad4b63470e403e6fa5cb2df6ff99be40aa1d2bd41bf07f26faa6d9b9c` |
| 复用第 2 次打开汇总 | `outputs/benchmarks/zh-inc-kl-r2-confirmation/run-01/summary.json` | `8b8cd2da403ea7db895bf9b51b25c3adfefd0eda6125d1db9203f73ad8353e50` |
| 复用 `rs-p05` `cons_s7` | `online-rsp05-cons-s7-colloq-r2-test/rows.jsonl` | `2bab03f2267ee311af34eba0223d9b8e4317d5a4fc862dc53dd7016cb43dca59` |
| 复用 `inc-kl-r2` `cons_s7` | `online-inc-kl-r2-cons-s7-colloq-r2-test/rows.jsonl` | `9d3143dd11808118fcb95fdff36c78fecbeb8ec5a14e9ea3867bb8fc79586604` |

## 评测范围（仅第 4 次打开 `ime-pinyin-zh-colloq-v1-r2` `test`）

- 仅打开 **`ime-pinyin-zh-colloq-v1-r2` `test`**（`797` 句簇 / `4,710` 输入 / `70,843` 状态转移）——为该集合第 4 次打开（前 3 次：`rs-p05` 2026-12-08、`inc-kl-r2` 2026-12-22、`vimeml-zh-v3-20m` 2026-12-29）。
- `tail_beam = 8` 仅修改在线滑窗增量搜索（`zh_inc_search.py`）；`ime-pinyin-zh-v1-r2` `test`、`ime-pinyin-zh-newword-v1` `test` 的整句解码以及 `ime-standard-zh-v1-r1` `blind` 候选池重排不调用该逻辑，数学上与 `zh-v3-20m-confirmation/run-01/` 完全相同，因此本次**不打开**上述三个集合。

## 假设与判定规则

在线参数：`mode = task, end_mode = cont_or_eos, cont_id = 37, cont_bias = -0.6, max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, warm_tail_syls = 3, hysteresis_eta = 0.6, beam = 12, rescore_top_k = 4, rescore_skip_margin = 3.5`；候选 `v3_s7_b12to8_g4` 设 `tail_beam = 8`，基线 `v3_s7_b12_g4` 设 `tail_beam = 0`。

统计检验为双侧句子簇符号翻转置换检验（`20,000` 次置换，`α = 0.05`）。

- **H1a**：`v3-s2` `v3_s7_b12to8_g4` 相对 `v3-s2` `v3_s7_b12_g4` 的 `mean_rows_key` 相对降幅 `>= 20.0%`。
- **H1b**：`v3-s2` `v3_s7_b12to8_g4` 相对 `rs-p05`（`cons_s7`）显著降低 `Flip ≥1c`（`net_flips < 0` 且 `p < 0.05`）。
- **守门 1a**：相对 `v3-s2` `v3_s7_b12_g4`，终局 Top-1 无统计显著下降（`not (diff < 0 and p < 0.05)`）。
- **守门 1b**：相对 `v3-s2` `v3_s7_b12_g4`，终局 Top-1 点估计差满足 `diff >= -0.50` 个百分点。
- **守门 2**：相对 `v3-s2` `v3_s7_b12_g4`，`Flip ≥1c` 无统计显著增加（`not (net_flips > 0 and p < 0.05)`）。
- **守门 3**：相对 `rs-p05`（`cons_s7`），终局 Top-1 无统计显著下降（`not (diff < 0 and p < 0.05)`）。

全部 6 项通过则 `decision.passed = true`，端侧可在常规客户端迭代中启用 `tail_beam = 8`（不替换模型权重文件）。

## 描述性指标与执行纪律

- 描述性指标（不入判定）：相对 `v3-s2` `v3_cons_s7` 与 `inc-kl-r2` `cons_s7` 的配对比较、按 `full / mixed / initials` 分拆表、`Flip ≥2c`、`A→B→A`、门控 `rescore` 跳过率，以及种子 1（`w6_m9_d384_s1`）`v3_s7_b12to8_g4` vs `v3_s7_b12_g4` 复现对照。
- 预检（打开 `test` 之前）：校验计划与代码已提交且未修改、全部登记 SHA256 一致；验证 `CONT_ID == 37` 与黄金固件 `144/144` 轨迹 / `20/20` 退格零偏差（确保 `tail_beam = 0` 完全向后兼容）；在 `V3_FIXTURES` 开发轨迹上验证 `v3_s7_b12to8_g4` 相对 `v3_s7_b12_g4` 的 `decode_rows` 降幅 `>= 20.0%`，并验证 `v3_s7_b12to8_g4` 下 `SnapshotStackDecoder` 退格自洽 `10/10`。
- 打开 `test` 前写入 `outputs/benchmarks/zh-v3-b12to8-confirmation/consumption.json`；结果文件仅保存汇总数字、标志位与簇 ID，不保存任何 `test` 句子或候选文本；只运行一次。

## 确认结果（2026-12-30，`run-01`）

见[确认报告](../reports/zh-v3-b12to8-confirmation-20261230/report.md)（`summary.json` SHA256 `1d1696d9…ad79`，`descriptive.json` SHA256 `0da440d3…d5b0`）：**`5 / 6` 项检查通过**（H1a `mean_rows_key` `−25.97%`、H1b 较 `rs-p05` `Flip ≥1c` `−634` `p = 0.00035`、守门 1b `−0.2548 >= −0.50` pt、守门 2 较 `b12_g4` `Flip ≥1c` `−163` `p = 5.00e-05`、守门 3 较 `rs-p05` Top-1 `−1.0403` pt `p = 0.0994` 均通过）。唯一未过项为守门 1a（`v3_s7_b12to8_g4` 较 `v3_s7_b12_g4` 终局 Top-1 `−0.2548` pt，`+2/−14`，`p = 0.0231`），严格 `decision.passed = false`。`ime-pinyin-zh-colloq-v1-r2` `test` 现记为已打开 4 次（`public-r2` 与 `newword` 保持 3 次）。
