# `vimeml-zh-v3` 发布范围

2026-12-29 起草。英文版见 [docs/zh/release-zh-v3-plan.md](../../zh/release-zh-v3-plan.md)。

## 发布模型

`Voltline/vimeml-zh-v3` 发布移动端中文第三代架构 `vimeml-zh-v3-20m`。桌面端 `200M` 与 `800M` 继续沿用 [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2)，不在 `v3` 仓库重复分发。

| 发布名称 | 端 | 参数 | 分词器 | 来源候选 | 默认解码 | 状态 |
| --- | --- | ---: | --- | --- | --- | --- |
| `vimeml-zh-v3-20m` | 手机（Core ML INT8 `kvbatch-v5`） | `17,776,896` | `12,288`（同 `v1`/`v2`，`68bd37c4…7e5a`） | `w6_m9_d384_s2-inc`（9L `d=384` 6:1 纯融合 MQA + RoPE + QK-norm，0 `ShortConv`） | `v3_s7_b12_g4`（`cons_s7` 同测，`CONT_ID = 37`） | 2026-12-29 按记偏离发布至 `Voltline/vimeml-zh-v3`（`12/13`，`10/10` 非 `g4` 全过，守门 2b `−1.5287` vs `−1.50` pt） |

## 仓库目录与 Core ML 补传分工

- Hugging Face 仓库 `Voltline/vimeml-zh-v3`：`20m/inference/`（FP32 权重 `weights.pt`、`config.json`、`tokenizer.model`、`manifest.json`）、`20m/evaluation/summary.json`、`readings/vime_pinyin.dict.yaml`、`source/`、`infer.py`、`verify_release.py`、`RELEASE.json`、`SHA256SUMS.txt`、`LICENSE`、`LICENSE-EXCEPTION`、`NOTICE.md`。
- 两个 Mac 构建的 Core ML `INT8 block-32` `.mlpackage` 目录（`20m/coreml/ios18-int8-block32/` 与 `20m/coreml/ios18-int8-block32-kvbatch-v5/`）由本地 macOS 环境通过 `scripts/zh/deployment/build_hf_release_zh_v3_20m.py --attach-coreml` 校验补传。
- 数据来源、许可与评测隔离口径同 `vimeml-zh-v2-20m`（未新增训练语料）。后续新口语语料增强（`r2.2-native`）在独立验证通过后再作为同架构权重更新评估。

## 发布门槛

1. Mac Core ML `kvbatch-v5` 对齐与 Swift 单测、iPhone 13 Pro 真机 5 项验收（见 [mac-zh-v3-20m.md](mac/mac-zh-v3-20m.md)）——已通过。
2. 单次预注册 `r2 test`（第三次打开，复用锁定的 `inc-kl-r2`、`rs-p05`、`colloq-c40` 逐条结果）与 `ime-standard-zh-v1-r1` `blind` 确认（[计划](benchmarks/confirmation-zh-v3-20m-plan.md) / [结果](reports/zh-v3-20m-confirmation-20261229/report.md)）——`12 / 13` 项通过（同策略 `v3_cons_s7` 与全量/Standard blind 的 `10 / 10` 项全部通过；门控 `v3_s7_b12_g4` 守门 2b `−1.5287` vs `−1.50` pt，严格 `decision.passed = false`）。
3. 2026-12-29 按记录偏离方案（`--default-policy v3_s7_b12_g4 --ship-g4-deviation`，因 iOS/Android 已接入 `s7_b12_g4` 且后续 Wave 7 可原地更新）发布至 `Voltline/vimeml-zh-v3`（初始 revision `1ffbec9d`，`563` 文件；两个 Mac Core ML `.mlpackage` 已于 revision `1a01e2c1` 完成补传与校验，`570` 文件，`coreml_status = attached`，`source_commit` `8b92d4f`，公开可见）。
4. 2026-12-30 衰减束策略 `v3_s7_b12to8_g4`（`tail_beam = 8`）单次确认（[计划](benchmarks/confirmation-zh-v3-b12to8-plan.md) / [结果](reports/zh-v3-b12to8-confirmation-20261230/report.md)，仅第 4 次打开 `ime-pinyin-zh-colloq-v1-r2` `test`）——`5 / 6` 项通过，守门 1a（Top-1 `−0.2548` pt，`+2/−14`，`p = 0.0231`）未过，严格 `decision.passed = false`；默认策略维持 `v3_s7_b12_g4`，除非客户端按记录偏离显式启用 `tail_beam = 8`（`mean_rows_key` `−25.97%`、`Flip ≥1c` `−163`）。
