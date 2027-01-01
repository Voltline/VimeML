# VimeML model card

## Model identity and availability

VimeML is a family of compact decoder-only language models for the Vime input method. This card covers the Japanese models in detail; the Chinese models are summarized in [Chinese models](#chinese-models), and each Hugging Face repository has its own full card. Public Japanese releases are [V1](https://huggingface.co/Voltline/vimeml-tiny-ja-v1), [V2.1](https://huggingface.co/Voltline/vimeml-tiny-ja-v2.1) and the research release [V4.2](https://huggingface.co/Voltline/vimeml-tiny-ja-v4.2). V2.0, V3 A, V3 B, V4-B, V4.1, V4.3 and V5 are experiment checkpoints. V4.2 was the deployed model until [vimeml-ja-v6-20m](https://huggingface.co/Voltline/vimeml-ja-v6) (kana-to-text generation and AzooKey rerank, with its own card) replaced it in Vime, with no fallback model; V2.1 is an earlier deployment. On mobile, [vimeml-ja-v7-20m](https://huggingface.co/Voltline/vimeml-ja-v7) (`jv7_m8_d384_s1-c40`, 8L `d=384` `Q=6/KV=1` pure fused MQA, `16,326,016` params, `kvbatch-v5` / `VML2`) passed preregistered test confirmation on 2027-01-01 (`H1` `+16` vs V4.2 `p = 0.0231`, `v6-20m` guards `−2`/`+1`, `H2` not met, `0` fallbacks; [confirmation report](docs/ja/reports/ja-v7-20m-confirmation-20270101/report.md)) to supersede `vimeml-ja-v6-20m` on mobile; desktop `200M` remains in `Voltline/vimeml-ja-v6`.

| Architecture | V1 | V2 / V2.1 / V3 experiments | V4 family (V4-B / V4.1 / V4.2) |
| --- | --- | --- | --- |
| Parameters | 7,386,624 | 12,537,920 | 15,070,848 |
| Vocabulary / context | 16,384 / 128 tokens | 16,384 / 128 tokens | 8,192 / 128 tokens |
| Hidden width / layers / attention heads | 256 / 4 / 4 | 320 / 6 / 5 | 384 / 7 / 6 |
| Feed-forward network | GELU, width 1,024 | SwiGLU, width 832 | SwiGLU, width 960 |
| Normalization | Pre-LayerNorm | Pre-RMSNorm, FP32 variance, epsilon 1e-5 | Pre-RMSNorm, epsilon 1e-5 |
| Attention / position representation | Causal SDPA / learned absolute embeddings | Causal SDPA / learned absolute embeddings | Causal SDPA / learned absolute embeddings |
| Output weights | Tied token embedding and LM head | Tied token embedding and LM head | Tied token embedding and LM head |
| Dropout | 0 | 0 | 0 |

V2 and V4 use bias-free linear layers. All families use SentencePiece Unigram with byte fallback and PAD/UNK/BOS/EOS IDs 0/1/2/3. V2 disables `add_dummy_prefix`; token IDs differ from V1. The V4 8K tokenizer reserves IDs 4–6 for conversion markers, which V4.2 does not use and generation excludes. Matching model, tokenizer, and manifests form a single artifact identity. The V4.2 client runtime was stateless; KV-cache Core ML graphs exist for V2.1 and V4.2 as validated research exports.

## Intended use

The primary task is reranking real AzooKey kana-to-kanji candidates using supplied left context. Scoring jointly tokenizes context and each candidate, then sums full-vocabulary log probabilities after the candidate pool's shared token prefix. This token-suffix likelihood is a scoring surrogate rather than an exact conditional probability over strings. Dictionary retrieval, tokenization, fallback, stable ordering, and search remain application-side responsibilities.

Short continuation and next-word suggestions are experimental. Instruction following, factual question answering, long-form generation, and general conversational assistance are outside the validated use cases. Generated continuations can repeat text or become semantically inconsistent.

## Training data and procedure

V1/V2 use a frozen sentence corpus from nine FineWeb2-Edu Japanese shards and Tatoeba: 25,713,003 unique sentences, with document-grouped train/validation/test splits of 25,185,368 / 260,337 / 267,298. Exact duplicate sentences share a split. Comprehensive semantic near-duplicate and benchmark-contamination audits were not completed.

V1 trains from random initialization for one epoch. V2.0 trains from random initialization for four epochs. V2.1 `restart1` continues from V2.0 step 375,000 for two epochs with a new AdamW optimizer. The subsequent `extend5` experiment carries optimizer state, runs 3.273 additional epochs, and selects step 40,000 as the deployed checkpoint. A deterministic 30% eligible-first-window prefix crop is used for V2 training, not validation.

V3 A adapts V2.1 to a JpnMix sample and two real-dialogue corpora. V3 B trains the V2 architecture from scratch on old V2 text, the selected eight-shard JpnMix pool, and the same dialogue sources. Dialogue contributes 5% of effective post-crop tokens; repeated exposure is not additional unique text. V3 does not replace V2.1. [Data](docs/ja/data.md) and [training](docs/ja/training/training-v2.md) provide artifact scope and configuration references.

The V4 family uses a new 8K tokenizer and a fixed 15.07M architecture. V4-B trains the original V2 text from random initialization; V4.1 adds dialogue and a reading-conditioned conversion objective; V4.2 removes the conversion objective and trains twenty epochs on the original text plus about 5% dialogue targets (12.1 billion supervised targets). Epoch 20 was selected on complete LM validation BPC before any IME scoring. [V4.2 training](docs/ja/training/training-v42.md) records data, objective and settings.

V4.3 extends the V4.2 recipe with nine more web shards; V5 trains the V4.3 recipe at d512/L8 (28,385,792 parameters, separate `tiny_gpt_v5` identity). V5 lowers validation BPC to 2.942180 but its IME Top-1 (Standard 514, Legacy 365, AJIMEE 145, historical development 124) is not significantly different from V4.2 or V4.3, so neither is released or converted. [V5 training](docs/ja/training/training-v5.md).

## Evaluation

The [README table](README.md#evaluation-summary) reports historical fixed-pool results. The V2.1 FP32 release has validation BPC 3.0802686, AJIMEE Top-1 144/200, historical development Top-1 122/137, and draft development Top-1 1,487/2,000. INT8 has 144/200, 122/137, and 1,481/2,000, respectively.

Standard Japanese IME development results are V2.1 505/728, V3 A 508/728, and selected V3 B 507/728. The originally held-out 725-case split has already been consumed and is now a fixed reference set. Scores are 535/725, 546/725, and 533/725. The corresponding historical 500-case regression scores are 374, 368, and 364. These small differences show no stable V3 deployment advantage.

V4.2 scores 523/728 on Standard development, 541/725 on the fixed reference (registered before scoring, run once), 370/500 on legacy regression, 139/200 on AJIMEE and 123/137 on historical development. Against V2.1 the reference difference is +6 (40 improvements, 34 regressions, p=0.56). Most Top-1 flips are notation variants of the same word; AJIMEE losses are mainly encyclopedic homophone errors. V4.2 is not a demonstrated accuracy improvement over V2.1: on the preregistered Standard v2 blind it is +22/729 (author-cluster p = 0.0508, not confirmed) and on the written-text homophone challenge −12/619 (not significant). It was nonetheless deployed until v6-20m. [Reference and regression analysis (Chinese)](docs/zh-CN/ja/reports/v42-20261020/reference-regressions.md).

Standard labels were reviewed by AI before initial candidate/model scoring; they are not native-speaker gold. Historical draft labels and the exposed reference set have separate roles. Case-level paired statistics are exploratory and do not account fully for author/user correlation, multiple comparisons, or development-based checkpoint selection. [Evaluation methodology](docs/ja/evaluation.md) describes denominators and fallback behavior.

## Core ML deployment and numerical limitations

The V2.1 package uses symmetric INT8 block-32 weight compression with FP32 computation and `CPU_ONLY`, targeting iOS 18 or later. Input is `int32[1,T]`, 1 ≤ T ≤ 128; output is raw `float32[1,T,16384]` logits. The package is 14.33 MB, versus 50.36 MB uncompressed.

Strict logits alignment fails after quantization: maximum absolute error 1.00949144, with mean absolute error 0.108517 at T=128. Uncompressed conversion passes the recorded tolerance. Small-set accuracy is unchanged, but distributions and rankings can still differ. The selected package remains an accepted deployment tradeoff supported by fixed-pool and limited-device measurements. It is unresolved whether the quantization failure is inherent to model size or architecture. [Quantization review](docs/ja/reports/mac-20261008/v21-quantization-review.md) retains the failure evidence.

The V4.2 package (deployed before v6-20m) uses the same INT8 recipe: 17.16 MB, output `float32[1,T,8192]`. Uncompressed conversion passes (maximum error 5.2e-5); INT8 fails strict alignment with maximum error 0.477 and mean 0.0495 at T=128, while Top-1 changes by at most one case per track. On an iPhone 16 Pro Max XCTest host, V4.2 INT8 runs 0.16–0.35 ms slower per `predict` call, has lower rerank p95 (120.9 vs 136.8 ms) and a 5.6 MB lower footprint peak than V2.1 INT8. Keyboard-extension memory and typing latency were not measured. [V4.2 Core ML report](docs/ja/reports/mac-20261020/v42-coreml.md).

## Chinese models

| Model | Parameters | Role | Release |
| --- | ---: | --- | --- |
| vimeml-tiny-zh-v1 | 20,036,736 | Reranks librime (rime-ice) pinyin candidates and predicts; replaced by vimeml-zh-v2-20m in Vime | [Voltline/vimeml-tiny-zh-v1](https://huggingface.co/Voltline/vimeml-tiny-zh-v1) |
| vimeml-zh-v3-20m | 17,776,896 | Third-generation mobile pure-MQA model (`s7_b12_g4`, `CONT_ID = 37`); iPhone/Android (recorded Guard 2b deviation) | [Voltline/vimeml-zh-v3](https://huggingface.co/Voltline/vimeml-zh-v3) `20m/` |
| vimeml-zh-v2-20m | 20,036,736 | Pinyin-to-sentence generation, Rime rerank and prediction in one model; superseded by v3-20m on mobile | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `20m/` |
| vimeml-zh-v2-200m | 193,625,088 | The same three tasks on desktop (PyTorch); public pinyin test 54.7%, Standard rerank 95.2% | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `200m/` |
| vimeml-zh-v2-800m | 776,524,928 | The same three tasks on desktop, most accurate; public pinyin test 63.3%, Standard rerank 95.3% | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `800m/` |

`vimeml-zh-v3-20m` (`w6_m9_d384_s2`, `tiny_gpt_zh_v3`) switches the mobile architecture to 9 layers, `d_model = d_emb = 384`, pure fused 6:1 MQA (`Q = 6, KV = 1, head_dim = 64`), SwiGLU `960`, `RoPE`, per-head `QK-norm`, and 0 `ShortConv` (`17,776,896` params, `CONT_ID = 37`, default `v3_s7_b12_g4`). On the `2026-12-29` confirmation (`r2` third opening + `Standard blind`), `12 / 13` checks passed (`10 / 10` non-`g4` checks passed; `H1a` `cons_s7` `Flip ≥1c` `−1.79` pt `p = 5.00e-05`, `H1b` `s7_b12_g4` `Flip ≥1c` `−0.66` pt `p = 0.0083`, `newword B` `+5.35` pt vs `c40`, `Standard blind` `94.46%` full / `35.27%` abbrev). It is released with a recorded Guard 2b deviation on `v3_s7_b12_g4` (`beam = 12`) vs `inc-kl-r2` (`cons_s7`, `beam = 16`): `−1.5287` pt vs the `−1.50` pt margin (`p = 0.0125`). Mac Core ML `kvbatch-v5` reaches `124/125` search agreement and `97.23%` Swift incremental agreement (`20/20` backspace); iPhone 13 Pro reaches `122/240` `f150` (`0` freeze drop), `e2e p50/p95 = 63.6/109.0 ms`, and `30.17 MiB` steady `phys_footprint` (`−51.4%` vs `v2`). Details: [v3 release scope](docs/zh/release-zh-v3-plan.md), [confirmation report](docs/zh/reports/zh-v3-20m-confirmation-20261229/report.md).

Both 20M v2/v1 models share one shape: 12,288-piece SentencePiece Unigram tokenizer, d384, nine layers, six heads, SwiGLU 960, RMSNorm, learned positions, tied head, context 128. v1 was trained from random weights on FineWeb2 `cmn_Hani` and LCCC. v2-20m continues from v1 through pinyin-task training, token-level distillation from the 200M, colloquial post-training (`colloq-c40`), new-word reuse (`rs-p05`), and full-replay KL incremental stability (`inc-kl-r2`, `CONT_ID = 37`). Full generation runs a beam search restricted by a reading dictionary (16 hypotheses per key position), then reranks the top 10 with the model's own LM score (`gen + 1.6 × lm`); streaming mobile decoding uses single-branch syllable-consensus sliding `[CTX]` (`cons_s7_cb06`).

Test results under preregistered plans:

- v1, Standard blind full-pinyin rerank: 93.8% against Rime's 72.3%.
- v2-20m (`inc-kl-r2`, 2026-12-22 confirmation, second opening of `r2` vs `rs-p05`): online `cons_s7` `Flip ≥1c` on `colloq-r2` test drops from `26.98%` to `25.32%` (`−1,175`, `p = 5.00e-05`, online Top-1 `39.19% → 39.94%`); full-decode rescored Top-1 is `42.42%` colloquial `r2`, `54.30%` public `r2`, and `30.73%` new-word `B` (`+6.00` pt vs `colloq-c40`, `p = 5.00e-05`); Standard blind full-pinyin rerank is `94.60%` (`1,367/1,445`, vs v1 `+24/−12`, `p = 0.0652`). Earlier `colloq-c40` r1 test results: public `51.4%` (shipped v1 path `31.0%`), colloquial `42.3%` (`kd-cont` `39.0%`).

Core ML packages are INT8 block-32, FP32 compute, CPU-only, iOS 18. The `inc-kl-r2` batched KV v4 package is `23,271,109` bytes (`22 MB` `.mlmodelc`). Its INT8 search matches the FP32 fixture displayed Top-1 on `123/125` cases (meets the 123 gate), Swift incremental Top-1 agreement is `97.74%` (`1,990/2,036`, `10/10` backspace exact), and on iPhone 13 Pro `>150 ms` list mutation drops from `25%–30%` (initials) to `0.0%` with practical 150 ms Top-1 `49.2% → 51.2%` (`cons_s7_cb06`). The pinyin benchmarks keep only sentences where three automatic readers agree; their readings were not hand-reviewed. The models have no safety tuning, and the Vime client filters their output with its own keyword blocking. Details: [README](README.md#chinese), [release scope](docs/zh/release-zh-v2-plan.md), [confirmation report](docs/zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md).

## Trilingual models

| Model | Parameters | Use | Release |
| --- | ---: | --- | --- |
| vimeml-multi-v1-1b | 1,041,855,232 | Desktop (FP32 PyTorch): ZH pinyin gen/rerank/predict, JA kana gen/rerank, EN next/prefix LM | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |
| vimeml-multi-v1-200m | 202,670,976 | Desktop (FP32 PyTorch, 1B-distilled): lighter trilingual companion (recorded ZH colloquial deviation) | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |

Both models use `Arch2Decoder` (`context_length = 512`, `pack_length = 2048` block-diagonal causal windows, Pre-RMSNorm, SwiGLU, RoPE `θ = 10000`, 4:1 GQA with `head_dim = 64` and QK-norm, tied embeddings, 32,768-piece SentencePiece Unigram vocabulary): `1b` has `d_model = 2048`, 22 layers, and `d_ff = 5504`; `200m` has `d_model = 896`, 16 layers, and `d_ff = 2432`. Both consume one epoch (`163.35B` packed tokens, `318,382` updates) of FineWeb `sample/100BT`, FineWeb-2 `cmn_Hani` + `jpn_Jpan`, LCCC-base, and Chinese/Japanese joint reading samples without Douban/MMChat/Tieba; `200m` adds `40,000` online logit-distillation updates (`20.52B` packed tokens) from `1b`.

Preregistered single-use confirmation results (`run-01`, zero fallbacks):

- `vimeml-multi-v1-1b` (`10 / 10` checks passed): ZH public `r2` rescored Top-1 `61.39%` (`+7.03` pts vs `zh-v2-20m`, `p = 5.00e-5`; gen `51.54%`), ZH colloquial `r2` rescored Top-1 `44.95%` (`+2.59` pts vs `zh-v2-20m`, `p = 0.00135`), Standard `blind` full `94.81%` (`zh-v1` `93.77%`), JA `kana` lenient Top-1 `89.17%` (`V4.2` `85.00%`, `p = 0.000550`; `ja-v6-20m` `88.00%`), JA `colloq` lenient Top-1 `91.83%` (`ja-v6-20m` `89.50%`, `p = 0.00258`; `ja-v6-200m` `90.00%`, `p = 0.0192`), and EN `ime-en-v1` KSR `67.05%` (Next-Word Top-1 `23.75%`, Prefix `p2` `66.00%`).
- `vimeml-multi-v1-200m` (`multi-200m-32k-kd`, `11 / 12` checks passed): clears `5 / 5` `kd_vs_ce` consistency guards (`en_ksr` `64.72%` vs CE `63.50%`, `+1.22` pt, `p = 0.0437`), ZH public `r2` `57.38%` (`+3.02` pts vs `zh-v2-20m`, `p = 0.00555`), Standard `blind` full `94.60%`, JA `kana` lenient Top-1 `89.67%` (`+28` vs `V4.2`, `p = 0.000250`; `+10` vs `ja-v6-20m`, `p = 0.0463`), and JA `colloq` lenient Top-1 `90.33%`. It misses the cross-family Chinese colloquial guard (`40.51%` vs Chinese-only dialogue-post-trained `vimeml-zh-v2-20m` `42.36%`, `-1.85` pts, `p = 0.0140`) and ships alongside `1b/` as a recorded deviation. `multi-1b-48k` stays research-only. Details: [release scope](docs/multi/release-multi-v1-plan.md), [confirmation report](docs/multi/reports/multi-v1-confirmation-20261208/report.md).

## Limitations and licensing

Candidate recall bounds reranking accuracy. Short context and sentence-oriented pretraining limit broader discourse handling. Web text can contain noise, biases, and personal information; cleaning is incomplete. Device measurements describe specific recorded sessions, not universal latency, memory, power, or long-term stability guarantees.

Project code and published weights use GPL-3.0-or-later with an additional permission for application distribution services such as the App Store ([LICENSE-EXCEPTION](LICENSE-EXCEPTION)); releases before 2026-10-22 used GPL-2.0-only. Libraries and datasets retain independent terms; [NOTICE.md](NOTICE.md) records attribution and redistribution boundaries. Model bundles contain aggregate benchmark results rather than restricted raw benchmark text. Published inference weights omit optimizer state and cannot resume training directly.
