# `vimeml-multi-v1` Desktop Release Scope

> [中文版](../zh-CN/multi/release-multi-v1-plan.md) · [Training Plan](training/training-multi-v1-plan.md) · [Development Evaluation Report](reports/multi-v1-eval-20261206/report.md) · [Test/Blind Confirmation Plan](benchmarks/confirmation-multi-v1-plan.md) · [Documentation Index](../index.md)

This document registers the release scope, model selection boundaries, release gates, and target artifact layout for **`vimeml-multi-v1`** before any `test` or `blind` split is opened.

---

## 1. Release Suite and Model Scope

Following offline development evaluation ([report](reports/multi-v1-eval-20261206/report.md)), the release ships a **dual-scale 32K Unigram (`32,768` pieces, `multi-unigram-32768`) PyTorch desktop suite**:

| Released Model | Directory | Candidate Arm | `final.pt` SHA256 | Notes |
| --- | --- | --- | --- | --- |
| **`vimeml-multi-v1-1b`** | `1b/` | `multi-1b-32k` (`1,041,855,232` params) | `0a5d2228e3ad4d6d4abcdf99f4061c16d17a94f8797829d4ba859bd29d06f91e` | Primary 32K 1B desktop model |
| **`vimeml-multi-v1-200m`** | `200m/` | Candidate `multi-200m-32k-kd` (`202,670,976` params)<br>Fallback `multi-200m-32k` | `ed0b9af1925c1386e0c222721def992ac786c6b90cf83223170912879ecafedd`<br>`086d762bb1129b89c00102f0137a11d9e5e0f2e4a0e1192b189ae23973db4870` | Ships the `1B -> 200M` distilled arm by default; falls back to `multi-200m-32k` if KD regresses on any JA/EN distillation guard while CE clears all external gates |

- **Research-only arm**: `multi-1b-48k` (`49,152` vocabulary) remains an internal research reference because it trailed 32K on Chinese `zh_pinyin` development reranking (`-0.96` pts) while adding `~50%` output-projection compute per decode step.
- **Target platform and compliance boundary**: Both models target **desktop PyTorch GPU execution** (exported as FP32 `model.pt` inference bundles). There are no Core ML packages and no mobile phone compliance gates. Consistent with `vimeml-zh-v2-800m`, desktop inference latency benchmarking is deferred and not required before publication.

---

## 2. Release Gates

Publishing to Hugging Face `Voltline/vimeml-multi-v1` requires all four gates to pass:

1. **Development completeness & preflight**: Complete Chinese `development` runs (`ime-pinyin-zh-colloq-v1` r1/r2, `ime-pinyin-zh-v1` r2, and `ime-predict-zh-v1` tracks A–D) and pass `confirm_multi_v1.py` development preflight with zero fallbacks.
2. **One-shot trilingual confirmation**: Open the six held-out `test` / `blind` splits once under the [confirmation plan](benchmarks/confirmation-multi-v1-plan.md) with `passed_1b == true` and `passed_200m == true`.
3. **Zero-drift FP32 bundle verification**: Export `1b/inference/` and `200m/inference/` via `export_multi_desktop_bundle.py`, confirming `max_abs_diff == 0.0` against source checkpoints on a trilingual ZH/JA/EN batch.
4. **Packaged release integrity & leak check**: Stage the complete `vimeml_hf_release_v1` tree via `build_hf_release_multi_v1.py`, pass `verify_release.py --hashes`, pass directory leak scanning, and verify standalone `infer.py` smoke calls across Chinese, Japanese, and English.

---

## 3. Repository Layout (`Voltline/vimeml-multi-v1`)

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

- Confirmation (`run-01`, [confirmation report](reports/multi-v1-confirmation-20261208/report.md), `summary_sha256` `39756f1d7f8bc2497432434efccb89486ce5918648a19bece916cde9ac8bb41b`): `vimeml-multi-v1-1b` (`multi-1b-32k`) passed all `10 / 10` checks; `vimeml-multi-v1-200m` (`multi-200m-32k-kd`) passed `11 / 12` checks (including `5 / 5` `kd_vs_ce` consistency checks and `+1.22` pt EN KSR gain over CE) and missed only the cross-family Chinese colloquial guard against dialogue-post-trained `vimeml-zh-v2-20m` (`40.51%` vs `42.36%`, `-1.85` pts, `p = 0.0140`), and ships alongside `1b/` in `Voltline/vimeml-multi-v1` (2026-12-08, `source_commit` `c1bb291`, Hugging Face revision `ed31a155` / `ed31a155b954d7b9e8fc5afaf258404875bd5566`) as a recorded cross-family deviation.
