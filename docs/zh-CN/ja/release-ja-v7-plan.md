# `vimeml-ja-v7` 发布范围

2027-01-01 起草。英文版见 [docs/ja/release-ja-v7-plan.md](../../ja/release-ja-v7-plan.md)。

## 发布模型

`Voltline/vimeml-ja-v7` 发布移动端日文新一代架构 `vimeml-ja-v7-20m`（纯融合 MQA `kvbatch-v5` / `VML2`，与中文 `vimeml-zh-v3-20m` 统一接口规范）。桌面端 `200M` 继续沿用 [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) `200m/`，不在 `v7` 仓库重复分发。

| 发布名称 | 端 | 参数 | 分词器 | 来源候选 | 推理接口 | 状态 |
| --- | --- | ---: | --- | --- | --- | --- |
| `vimeml-ja-v7-20m` | 手机（Core ML INT8 `kvbatch-v5` / `VML2`） | `16,326,016` | `12,288`（同 `v6`，`61d71460…aa53`） | `jv7_m8_d384_s1-c40`（8L `d=384` 6:1 纯融合 MQA + `RoPE` + `QK-norm`，0 `ShortConv`） | `kvbatch-v5`（`kv_layers = 8`, `kv_heads = 1`, `head_dim = 64`, `conv_layers = 0`, `has_qkv_conv = false`） | 2027-01-01 已发布至 `Voltline/vimeml-ja-v7`（revision `854fc05d`，`source_commit 10d7a85`，待本地补传 Core ML） |

## 仓库目录与 Core ML 补传分工

- Hugging Face 仓库 `Voltline/vimeml-ja-v7`：`20m/inference/`（FP32 `weights.pt`、`config.json`、`tokenizer.model`、`manifest.json`）、`20m/evaluation/summary.json`、`readings/kana-index.json`、`source/`、`infer.py`、`verify_release.py`、`RELEASE.json`、`SHA256SUMS.txt`、`LICENSE`、`LICENSE-EXCEPTION`、`NOTICE.md`。
- Mac 构建的两个 Core ML `INT8 block-32` `.mlpackage`（`20m/coreml/ios18-int8-block32/` 与 `20m/coreml/ios18-int8-block32-kvbatch-v5/`）由本地 macOS 环境通过 `scripts/ja/deployment/build_hf_release_ja_v7_20m.py --attach-coreml` 校验补传（`manifest.json` SHA256 须与 `20m/inference/manifest.json` 一致：`96047a5a770037e14dcc1b2f69e57634fa469b3c9a39d59c23d481d1c62687c5`）。
- 数据来源、许可与评测隔离口径同 `vimeml-ja-v6-20m`（未新增训练语料）。

## 发布门槛

1. Wave 1 开发集与 `kvbatch-v5` 校验（[训练记录](training/training-ja-v7-20m-plan.md)）——已通过（`jv7_m8_d384_s1`：kana `534/447`、colloq `539/457`、Standard `520/728`）。
2. Mac Core ML `kvbatch-v5`（`fp32kv`）与 iPhone 13 Pro 真机配对验收（[报告](mac/mac-ja-v7-20m.md)）——已通过（`rerank -14.0%`、`generateAndMerge -18.3%`、`ΔPeak 35.5 MiB` `-27.1%`、3×65s `100% <= 60 ms`、`.mlmodelc` `18.74 MiB`）。
3. 单次预注册 `ime-kana-ja-v1` & `ime-kana-ja-colloq-v1` `test` 确认（[计划](benchmarks/confirmation-ja-v7-20m-plan.md)、[报告](reports/ja-v7-20m-confirmation-20270101/report.md)）——已通过（2027-01-01，`H1` `+16` `p=0.0231`，`v6-20m` 守门 kana `−2` / colloq `+1`，`H2` 未通过，`0` 回退）。
