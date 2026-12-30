# `vimeml-zh-v3` Release Scope

Drafted 2026-12-29. Chinese source: [docs/zh-CN/zh/release-zh-v3-plan.md](../../zh-CN/zh/release-zh-v3-plan.md).

## Released Model

`Voltline/vimeml-zh-v3` ships the third-generation mobile Chinese model `vimeml-zh-v3-20m`. Desktop `200M` and `800M` remain in [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) and are not duplicated in `v3`.

| Release | Target | Params | Tokenizer | Candidate | Default decoding | Status |
| --- | --- | ---: | --- | --- | --- | --- |
| `vimeml-zh-v3-20m` | Mobile (Core ML INT8 `kvbatch-v5`) | `17,776,896` | `12,288` (same as `v1`/`v2`, `68bd37c4…7e5a`) | `w6_m9_d384_s2-inc` (9L `d=384` 6:1 pure fused MQA + RoPE + QK-norm, 0 `ShortConv`) | `v3_s7_b12_g4` (`cons_s7` also checked, `CONT_ID = 37`) | Released 2026-12-29 to `Voltline/vimeml-zh-v3` with recorded deviation (`12/13`, `10/10` non-`g4` passed, Guard 2b `−1.5287` vs `−1.50` pt) |

## Repository Layout and Core ML Upload Split

- `Voltline/vimeml-zh-v3`: `20m/inference/` (FP32 `weights.pt`, `config.json`, `tokenizer.model`, `manifest.json`), `20m/evaluation/summary.json`, `readings/vime_pinyin.dict.yaml`, `source/`, `infer.py`, `verify_release.py`, `RELEASE.json`, `SHA256SUMS.txt`, `LICENSE`, `LICENSE-EXCEPTION`, and `NOTICE.md`.
- The two Mac-built Core ML `INT8 block-32` `.mlpackage` folders (`20m/coreml/ios18-int8-block32/` and `20m/coreml/ios18-int8-block32-kvbatch-v5/`) are attached and uploaded from macOS via `scripts/zh/deployment/build_hf_release_zh_v3_20m.py --attach-coreml`.
- Training data sources, licenses, and benchmark isolation are identical to `vimeml-zh-v2-20m` (no new training corpus added). Any future spoken-corpus expansion is evaluated separately as a drop-in weight update for this same architecture.

## Release Gates

1. Mac Core ML `kvbatch-v5` alignment, Swift tests, and iPhone 13 Pro 5-item verification ([mac-zh-v3-20m.md](mac/mac-zh-v3-20m.md)) — passed.
2. One-shot preregistered `r2 test` (third opening, reusing locked `inc-kl-r2`, `rs-p05`, and `colloq-c40` rows) and `ime-standard-zh-v1-r1` `blind` confirmation ([plan](benchmarks/confirmation-zh-v3-20m-plan.md) / [result](reports/zh-v3-20m-confirmation-20261229/report.md)) — `12 / 13` checks passed (`10 / 10` non-`g4` checks covering same-policy `v3_cons_s7`, full decode, and Standard blind passed; `v3_s7_b12_g4` Guard 2b `−1.5287` vs `−1.50` pt, strict `decision.passed = false`).
3. Released 2026-12-29 to `Voltline/vimeml-zh-v3` (initial revision `1ffbec9d`, `563` files; Mac Core ML `.mlpackage` folders attached at revision `1a01e2c1`, `570` verified files, `coreml_status = attached`, `source_commit` `8b92d4f`, public) with `--default-policy v3_s7_b12_g4 --ship-g4-deviation` (matching existing iOS/Android `s7_b12_g4` integration, with future Wave 7 updates planned in place).
4. 2026-12-30 decaying-beam `v3_s7_b12to8_g4` (`tail_beam = 8`) single-shot confirmation ([plan](benchmarks/confirmation-zh-v3-b12to8-plan.md) / [result](reports/zh-v3-b12to8-confirmation-20261230/report.md), fourth opening of `ime-pinyin-zh-colloq-v1-r2` `test` only) — `5 / 6` checks passed, Guard 1a (Top-1 `−0.2548` pt, `+2/−14`, `p = 0.0231`) failed, strict `decision.passed = false`; `v3_s7_b12_g4` stays the strictly confirmed default unless client integration opts into `tail_beam = 8` as a recorded deviation (`mean_rows_key` `−25.97%`, `Flip ≥1c` `−163`).
