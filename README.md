<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vimeml-logo-dark.svg">
  <img src="docs/assets/vimeml-logo.svg" width="128" height="128" alt="VimeML">
</picture>

# VimeML

[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-Voltline-FFD21E)](https://huggingface.co/Voltline) ![Languages](https://img.shields.io/badge/languages-%E4%B8%AD%E6%96%87%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20English-2474F5) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-training%20%26%20desktop-EE4C2C?logo=pytorch&logoColor=white) ![Core ML](https://img.shields.io/badge/Core%20ML-INT8%20on%20iPhone-black?logo=apple&logoColor=white) [![License](https://img.shields.io/badge/license-GPL--3.0--or--later-green)](LICENSE)

</div>

Compact causal language models for the Vime input method.

- **Chinese.** The v2 models generate sentences directly from pinyin keys, rerank librime (rime-ice) candidates and predict the next phrase. One model does all three jobs.
- **Japanese.** The v6 models generate the conversion directly from a kana reading and rerank AzooKey candidates together with their own, using left context.
- **Trilingual.** `vimeml-multi-v1` pairs `1b` (`1,041.9M`) and distilled `200m` (`202.7M`) desktop PyTorch models with a shared 32,768-piece vocabulary for Chinese pinyin conversion/reranking/prediction, Japanese kana conversion/reranking, and English pure-LM next-word/prefix completion.

These are custom PyTorch models for input methods. They are not instruction-tuned assistants and not Transformers `AutoModel` integrations.

[中文说明](README.zh-CN.md) · [Documentation index](docs/index.md) · [Model card](MODEL_CARD.md) · [Licensing and attribution](NOTICE.md)

## Releases

| Model | Language | Parameters | Use | Hugging Face |
| --- | --- | ---: | --- | --- |
| **vimeml-zh-v2-20m** | Chinese | 20,036,736 | iPhone: pinyin generation, Rime rerank, prediction (Core ML INT8) | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `20m/` |
| **vimeml-zh-v2-200m** | Chinese | 193,625,088 | Desktop (PyTorch, GPU): the same three jobs | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `200m/` |
| **vimeml-zh-v2-800m** | Chinese | 776,524,928 | Desktop (PyTorch, GPU): the same three jobs, most accurate | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `800m/` |
| vimeml-tiny-zh-v1 | Chinese | 20,036,736 | iPhone: Rime rerank and prediction; replaced by v2-20m in Vime (no fallback) | [Voltline/vimeml-tiny-zh-v1](https://huggingface.co/Voltline/vimeml-tiny-zh-v1) |
| **vimeml-ja-v6-20m** | Japanese | 20,036,736 | iPhone: kana-to-text generation and AzooKey rerank (Core ML INT8) | [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) `20m/` |
| V4.2 | Japanese | 15,070,848 | iPhone: AzooKey rerank; replaced by v6-20m in Vime (no fallback) | [Voltline/vimeml-tiny-ja-v4.2](https://huggingface.co/Voltline/vimeml-tiny-ja-v4.2) |
| V2.1 | Japanese | 12,537,920 | Previous deployment | [Voltline/vimeml-tiny-ja-v2.1](https://huggingface.co/Voltline/vimeml-tiny-ja-v2.1) |
| **vimeml-multi-v1-1b** | ZH / JA / EN | 1,041,855,232 | Desktop (PyTorch): ZH pinyin, JA kana, EN next/prefix LM | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |
| **vimeml-multi-v1-200m** | ZH / JA / EN | 202,670,976 | Desktop (PyTorch, KD from 1B): lighter trilingual companion (recorded ZH colloquial deviation) | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |
| V1 | Japanese | 7,386,624 | Baseline | [Voltline/vimeml-tiny-ja-v1](https://huggingface.co/Voltline/vimeml-tiny-ja-v1) |

Each release holds inference weights (no optimizer state), the tokenizer, Core ML packages, a frozen copy of the source, and aggregate evaluation results. Training checkpoints, corpora and private benchmark text are not published.

## Chinese

### v2: pinyin to sentence

| Model | Target | Status |
| --- | --- | --- |
| `vimeml-zh-v2-20m` | iPhone | Released 2026-11-23 (`colloq-c40`), updated 2026-12-08 (`rs-p05`), confirmed 2026-12-22 (`inc-kl-r2` + `cons_s7_cb06`) |
| `vimeml-zh-v2-200m` | Desktop | Released 2026-11-23 (`200m/`; public pinyin 54.7%) |
| `vimeml-zh-v2-800m` | Desktop | Released 2026-11-24 (`800m/`; public pinyin 63.3%) |

All v2 models share v1's 12,288-piece tokenizer. The prompt is the text before the cursor (up to 64 characters), then the keys: full pinyin, initials, or a mix. Beam search keeps 16 hypotheses per key position, and a character is allowed only if its reading or initial matches the next keys. The top 10 sentences are rescored by the same model in language-model mode.

**vimeml-zh-v2-20m** started from v1, then went through pinyin-task training, distillation from the 200M, colloquial post-training (`colloq-c40`), new-word reuse (`rs-p05`), and full-replay KL incremental stability (`inc-kl-r2`, `CONT_ID = 37`) ([lineage and method](https://huggingface.co/Voltline/vimeml-zh-v2)). Preregistered confirmation results (`2026-12-22` second opening of `r2` vs `rs-p05` plus `Standard blind`; earlier `r1` test numbers on `colloq-c40` kept for reference):

| Test set | Baseline | `inc-kl-r2` | Note |
| --- | ---: | ---: | --- |
| `ime-pinyin-zh-colloq-v1-r2` test online `cons_s7` `Flip ≥1c` | `26.98%` (`19,113`) | **`25.32%` (`17,938`)** | `−1,175`, `−1.66` pt, `p = 5.00e-05` (online Top-1 `39.19% → 39.94%`) |
| `ime-pinyin-zh-colloq-v1-r2` test full-decode rescored Top-1 | `42.36%` (`rs-p05`) | **`42.42%`** | `+0.06` pt, `p = 0.892` |
| `ime-pinyin-zh-v1-r2` test full-decode rescored Top-1 | `54.36%` (`rs-p05`) | **`54.30%`** | `−0.06` pt, `p = 0.934` |
| `ime-pinyin-zh-newword-v1` test `B` rescored Top-1 | `24.73%` (`c40`) / `31.16%` (`rs-p05`) | **`30.73%`** | `+6.00` pt vs `c40` (`p = 5.00e-05`), `−0.43` pt vs `rs-p05` (`p = 0.652`) |
| `ime-standard-zh-v1-r1` blind full-pinyin rerank | `93.77%` (`zh-v1`) / `94.33%` (`rs-p05`) | **`94.60%` (`1,367/1,445`)** | `+24/−12` vs `zh-v1` (`p = 0.0652`), `+5/−1` vs `rs-p05` (`p = 0.219`) |

Reports: [v2-20m confirmation](docs/zh/reports/zh-v2-confirmation-20261120/report.md), [colloquial confirmation](docs/zh/reports/zh-colloq-confirmation-20261123/report.md), [new-word reuse confirmation](docs/zh/reports/zh-newword-reuse-confirmation-20261208/report.md), [incremental stability confirmation](docs/zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md), [release scope](docs/zh/release-zh-v2-plan.md).

On the phone, v2-20m (`inc-kl-r2`) runs as one batched-KV v4 Core ML INT8 package (`23,271,109` bytes, `22 MB` `.mlmodelc`) with single-branch syllable-consensus sliding decoding (`cons_s7_cb06`, `cont_id = 37`). On Mac it aligns at `max_abs = 5.82e-05` (`123/125` 125-case fixture Top-1, `97.74%` Swift incremental agreement, `10/10` backspace exact). On iPhone 13 Pro (240 paired items, `zh.pauseDelayMs = 0`), `>150 ms` list mutation drops from `14.6%` (`25.0%` initials) to **`0.0%`**, practical 150 ms Top-1 moves `49.2% → 51.2%`, `13+` syllable `p95` caps at `106–111 ms` (vs `288.5 ms`), and 200 s `phys_footprint` peaks at `41.52 MiB` ([inc-kl-r2 Mac & 13 Pro report](docs/zh/mac/mac-zh-v2-20m-inc-kl-r2.md)).

The desktop models run in PyTorch. With CUDA graphs in FP16 on a laptop GPU, the 200M takes 83/205 ms p50/p95 per input, including search and rescoring ([desktop latency](docs/zh/reports/zh-desktop-latency-20261118/report.md)). On the public pinyin test it reaches 54.7% (full pinyin 86.5%), and its Standard rerank is 95.2% against v1's 93.8% ([200M confirmation](docs/zh/reports/zh-v2-200m-confirmation-20261123/report.md)). The 800M (second architecture, chosen over the first on development: [arch2 evaluation](docs/zh/reports/zh-800m-arch2-eval-20261123/report.md)) reaches 63.3% on the same test (full pinyin 88.7%), 8.6 points above the 200M, with a Standard rerank of 95.3% ([800M confirmation](docs/zh/reports/zh-v2-800m-confirmation-20261124/report.md)).

### v1: candidate reranking

`vimeml-tiny-zh-v1` reranks the pinyin candidates of librime with rime-ice using left context. It was trained from random initialization on 22.4B characters of cleaned FineWeb2 `cmn_Hani` web text and LCCC dialogue. Internal code and paths use the codename `zh13`. The Hugging Face release includes the stateless Core ML package and the batched KV packages up to v4 (shared prefix, one multifunction package).

Blind exact Top-1 on `ime-standard-zh-v1-r1` (CrossWOZ, RiSAWOZ, KdConv dialogue turns; AI-reviewed labels). The models rerank a frozen 20-candidate pool from rime-ice:

| System | Full pinyin / 1,445 | Abbreviated / 964 |
| --- | ---: | ---: |
| **vimeml-tiny-zh-v1** | **93.8%** | **35.0%** |
| Qwen2.5-0.5B, same pool and scoring | 91.8% | 31.0% |
| Qwen3-0.6B-Base, same pool and scoring | 89.2% | 30.6% |
| rime-ice + Wanxiang grammar model | 82.2% | 15.7% |
| rime-ice (candidate pool source) | 72.2% | 14.6% |

The preregistered confirmation against Rime passed (+329/−19, p = 3.6e-74). Reports (Chinese): [plan](docs/zh-CN/zh/training/training-zh-v1-plan.md), [training](docs/zh-CN/zh/reports/zh-v1-20261110/training.md), [blind and baselines](docs/zh-CN/zh/reports/zh-v1-20261111/blind-and-baselines.md), [iOS release](docs/zh-CN/zh/reports/zh-v1-20261111/ios-release.md).

## Japanese

### v6: kana to text

| Model | Target | Status |
| --- | --- | --- |
| `vimeml-ja-v6-20m` | iPhone, Core ML INT8 batched KV | Released 2026-11-28; replaces V4.2 in Vime, with no fallback model |
| `vimeml-ja-v6-200m` | Desktop, PyTorch | Released 2026-11-28 in Hugging Face `200m/` (revision `fb554807`) |

One model generates candidates from the kana reading (constrained beam 16, top 10), merges them with AzooKey's top 20 and orders the list by `gen_score + 1.6 × lm_score`. On the `ime-kana-ja-v1` test (600 items, opened once under a preregistered plan) lenient Top-1 is 88.00% for v6-20m and 89.33% for v6-200m, against 85.00% for V4.2 reranking (p 0.0024 and 0.00095); the two v6 models do not differ significantly. On iPhone 13 Pro the reranked AzooKey list is within 60 ms on every keystroke (p50 24.8 ms); on a laptop GPU (CUDA graphs, FP16) the 200M's full flow takes 115/280 ms p50/p95 ([desktop latency](docs/ja/reports/ja-v6-desktop-latency-20261128/report.md)). Details: [release scope](docs/ja/release-ja-v6-plan.md), [20M confirmation](docs/ja/reports/ja-gen-confirmation-20261128/report.md), [200M confirmation](docs/ja/reports/ja-v6-200m-confirmation-20261128/report.md), [Mac and devices](docs/ja/reports/mac-20261128/ja-v6-20m.md).

### V4.2

V4.2 epoch 20 was the deployed model before v6-20m: INT8 block-32 weights, FP32 compute, CPU-only Core ML on iOS 18, a 17.16 MB package. It replaced V2.1 `extend5` step 40,000.

Exact Top-1 on fixed AzooKey candidate pools (Standard labels are AI-reviewed):

| Model | Standard dev / 728 | Fixed reference / 725 | Legacy / 500 | AJIMEE / 200 |
| --- | ---: | ---: | ---: | ---: |
| V2.1 FP32 | 505 | 535 | 374 | 144 |
| V4.2 FP32 | **523** | 541 | 370 | 139 |
| V4.2 INT8 (previously deployed) | 522 | — | 371 | 139 |
| V5 epoch 30 | 514 | — | 365 | **145** |

V4.2 and V2.1 are not significantly different. On the preregistered Standard v2 blind, V4.2 scores 598/729 against 576 (author-cluster p = 0.0508, just short of the threshold). V3, V4-B, V4.1, V4.3, V5 and the WSD runs are completed experiments that did not replace V4.2. V5 lowers validation BPC by 0.10 without moving IME Top-1. V4.4 measured the seed noise band (Standard 501–523), and a four-seed ensemble reached 619 on the blind.

Details: [evaluation](docs/ja/evaluation.md), [V4.2 training](docs/ja/training/training-v42.md), [V4.2 Core ML](docs/ja/reports/mac-20261020/v42-coreml.md), [V4.4 ablation](docs/ja/training/training-v44.md), [confirmation results (Chinese)](docs/zh-CN/ja/benchmarks/confirmation-v2-results-20261021.md).

## Trilingual

| Model | Parameters | Vocabulary | ZH `r2` / Standard `full` | JA `kana` / `colloq` lenient | EN KSR | Release |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `vimeml-multi-v1-200m` (`multi-200m-32k-kd`) | 202,670,976 | 32,768 | 57.38% / 94.60% | 89.67% / 90.33% | 64.72% | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |
| `vimeml-multi-v1-1b` (`multi-1b-32k`) | 1,041,855,232 | 32,768 | 61.39% / 94.81% | 89.17% / 91.83% | 67.05% | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |

Both published checkpoints share an `Arch2Decoder` layout (`context_length = 512`, 32,768 SentencePiece Unigram vocabulary, RoPE, 4:1 GQA, QK-norm) trained on one pass of cleaned FineWeb (`sample/100BT`), FineWeb-2 `cmn_Hani` + `jpn_Jpan`, LCCC-base, and Chinese/Japanese joint reading samples (`163.35B` packed tokens). `vimeml-multi-v1-1b` passes all ten preregistered confirmation checks; `vimeml-multi-v1-200m` passes `11 / 12` checks and is shipped with a recorded cross-family deviation on Chinese colloquial pinyin (`40.51%` vs dialogue-post-trained `vimeml-zh-v2-20m` `42.36%`, `p = 0.0140`). `multi-1b-48k` stays research-only.

Details: [trilingual plan](docs/multi/training/training-multi-v1-plan.md), [development evaluation](docs/multi/reports/multi-v1-eval-20261206/report.md), [desktop release scope](docs/multi/release-multi-v1-plan.md), [confirmation report](docs/multi/reports/multi-v1-confirmation-20261208/report.md).

## Installation

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

`requirements.txt` pins the platform-specific versions. `requirements/` adds the Linux CUDA training environment (`cuda.txt`), benchmark preparation (`evaluation.txt`) and external-model comparisons (`external-eval.txt`).

To run a released model, use the Hugging Face bundle on its own: each one includes its source and an `infer.py` (for v2, `python infer.py --keys woxiangchifan --context 今天中午`). The source repository runs from local checkpoints and their manifests. Core ML conversion and runtime checks need macOS. The iOS client lives in the separate Vime repository.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/vimeml/` | Corpus processing, tokenization, training, evaluation and deployment |
| `scripts/` | Command-line entry points: `zh/`, `ja/`, and `multi/` per line, `common/` shared, each split by subsystem |
| `configs/` | Versioned experiment and data configurations, in `zh/`, `ja/`, and `multi/` |
| `requirements/` | Extra dependency pins |
| `docs/` | English documentation and dated experiment records, in `zh/`, `ja/`, and `multi/` |
| `docs/zh-CN/` | Chinese documentation; the reference text for plans registered in Chinese |
| `examples/ios/` | Core ML probe, SentencePiece bridge, historical client integration |
| `templates/` | Artifact exchange templates |
| `tests/` | Targeted tests |
| `datasets/`, `artifacts/`, `outputs/`, `runs/`, `handoff/` | Local, Git-ignored data, models, results and transfers |

## License

Code and published weights use GPL-3.0-or-later, with an additional permission under section 7 for app-store distribution ([LICENSE-EXCEPTION](LICENSE-EXCEPTION)). Releases before 2026-10-22 used GPL-2.0-only. Datasets and third-party components keep their own terms; [NOTICE.md](NOTICE.md) lists the attribution that applications bundling a model must show. [Contribution conventions](CONTRIBUTING.md).
