# `vimeml-ja-v7` release scope

> [Chinese version](../zh-CN/ja/release-ja-v7-plan.md)

Drafted 2027-01-01. `Voltline/vimeml-ja-v7` ships the next-generation mobile Japanese architecture `vimeml-ja-v7-20m` (pure fused MQA `kvbatch-v5` / `VML2`, unifying the mobile runtime contract with `vimeml-zh-v3-20m`). Desktop `200M` remains in [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) `200m/`.

| Release | Target | Params | Tokenizer | Source | Runtime contract | Status |
| --- | --- | ---: | --- | --- | --- | --- |
| `vimeml-ja-v7-20m` | phone (Core ML INT8 `kvbatch-v5` / `VML2`) | `16,326,016` | `12,288` (same as `v6`, `61d71460…aa53`) | `jv7_m8_d384_s1-c40` (8L `d=384` 6:1 pure fused MQA + `RoPE` + `QK-norm`, 0 `ShortConv`) | `kvbatch-v5` (`kv_layers = 8`, `kv_heads = 1`, `head_dim = 64`, `conv_layers = 0`, `has_qkv_conv = false`) | Released 2027-01-01 to `Voltline/vimeml-ja-v7` (revision `854fc05d`, `source_commit 10d7a85`; pending local Core ML attach) |

## Repository layout and Core ML attachment

- `Voltline/vimeml-ja-v7`: `20m/inference/` (FP32 `weights.pt`, `config.json`, `tokenizer.model`, `manifest.json`), `20m/evaluation/summary.json`, `readings/kana-index.json`, `source/`, `infer.py`, `verify_release.py`, `RELEASE.json`, `SHA256SUMS.txt`, `LICENSE`, `LICENSE-EXCEPTION`, `NOTICE.md`.
- Mac-built Core ML `INT8 block-32` `.mlpackage` folders (`20m/coreml/ios18-int8-block32/` and `20m/coreml/ios18-int8-block32-kvbatch-v5/`) attach via `scripts/ja/deployment/build_hf_release_ja_v7_20m.py --attach-coreml`, matched to bundle manifest SHA256 `96047a5a770037e14dcc1b2f69e57634fa469b3c9a39d59c23d481d1c62687c5`.
- Same corpora, licenses, and evaluation isolation as `vimeml-ja-v6-20m` (no new training data).

## Release gates

1. Wave 1 development and `kvbatch-v5` parity ([training record](training/training-ja-v7-20m-plan.md)) — passed (`jv7_m8_d384_s1`: kana `534/447`, colloq `539/457`, Standard `520/728`).
2. Mac Core ML `kvbatch-v5` (`fp32kv`) and iPhone 13 Pro paired evaluation ([report](mac/mac-ja-v7-20m.md)) — passed (`rerank -14.0%`, `generateAndMerge -18.3%`, `ΔPeak 35.5 MiB` `-27.1%`, 3×65s `100% <= 60 ms`, `.mlmodelc` `18.74 MiB`).
3. Single preregistered `ime-kana-ja-v1` & `ime-kana-ja-colloq-v1` `test` confirmation ([plan](benchmarks/confirmation-ja-v7-20m-plan.md), [report](reports/ja-v7-20m-confirmation-20270101/report.md)) — passed (2027-01-01, `H1` `+16` `p=0.0231`, `v6-20m` guards kana `−2` / colloq `+1`, `H2` not met, `0` fallbacks).
