# vimeml-zh-v2 release scope

Drafted 2026-11-15. This page fixes which Chinese v2 models are released, which work counts only as v2 research, and the gates each model passes before release. Training rules stay in each model's training plan; blind and public-test confirmation runs get their own preregistered plans, and this page sets only the principles. The Chinese version, [docs/zh-CN/zh/release-zh-v2-plan.md](../zh-CN/zh/release-zh-v2-plan.md), is the reference text; this page is its translation.

## What v2 is

v2 is the Chinese model line after vimeml-tiny-zh-v1. Every v2 model can **generate sentences directly from pinyin**: keys go in and the model writes the text, instead of only reranking Rime's candidates. Following the [three-task plan](benchmarks/predict-zh-plan.md), one model does rerank, prediction and pinyin generation. Pinyin generation is required, and every new model has a KV cache.

### Released models

| Release name | Platform | Size | Tokenizer | Candidate | Status |
| --- | --- | ---: | --- | --- | --- |
| `vimeml-zh-v2-20m` | mobile | ~20M | 12K (same as v1) | `inc-kl-r2`: `rs-p05` plus full-replay KL incremental stability ([plan](training/training-zh-incremental-stability-plan.md)), paired with consensus sliding decoding (`cons_s7_cb06`, `cont_id = 37`); replaces `rs-p05` on 2026-12-22. `rs-p05` replaced `colloq-c40` on 2026-12-08, which replaced `kd-cont` on 2026-11-23 | **confirmed 2026-12-22; cleared for Vime merge and `Voltline/vimeml-zh-v2` `20m/` update**: `r2` test online `cons_s7` `Flip ≥1c` `−1,175` (`−1.66` pt, `p = 5.00e-05`), final Top-1 `39.94%`, full `colloq-r2` `42.42%` / `public-r2` `54.30%` / new-word `B` `30.73%` / `Standard blind` `94.60%` ([report](reports/zh-inc-kl-r2-confirmation-20261222/report.md)); Mac and 13 Pro: [result](mac/mac-zh-v2-20m-inc-kl-r2.md). Previous `rs-p05` (2026-12-08, revision `f8c55208`): [report](reports/zh-newword-reuse-confirmation-20261208/report.md) |
| `vimeml-zh-v2-200m` | desktop | ~200M | 12K | 12K joint pinyin pretraining `zh200m-12k-pinyin-pt`, rescoring with its own scores | passed development evaluation ([report](reports/zh-200m-pinyin-eval-20261116/report.md)); desktop latency 83/205 ms p50/p95 with CUDA graphs in FP16 ([report](reports/zh-desktop-latency-20261118/report.md)); test confirmation passed 2026-11-23: public pinyin 54.7% (`kd-cont` 49.1, c40 51.4), Standard rerank net +21 over v1 ([report](reports/zh-v2-200m-confirmation-20261123/report.md)); **released** 2026-11-23 in `Voltline/vimeml-zh-v2` (`200m/`, revision `0ec5fcb5`; FP32 bundle from `scripts/zh/deployment/export_zh_desktop_bundle.py`) |
| `vimeml-zh-v2-800m` | desktop | 777M (arch2) | 12K | joint pinyin pretraining, [arch2](training/training-zh-800m-arch2-plan.md) | arch2 chosen on development ([evaluation](reports/zh-800m-arch2-eval-20261123/report.md)); confirmed on test 2026-11-24: public pinyin 63.3% (200M 54.7), Standard rerank 95.3% ([report](reports/zh-v2-800m-confirmation-20261124/report.md)); **released** 2026-11-24 in `Voltline/vimeml-zh-v2` (`800m/`, revision `e5296ee8`) |

- **20M** is the mobile model and keeps v1's deployment: Core ML INT8, batched KV decoding and bucketed beam search.
  - Online, v1 rescores the top 10 generated candidates (see [inference-time rescoring](../zh-CN/zh/reports/zh-pinyin-rescore-20261115/report.md)).
  - **One model on the phone** (decided 2026-11-16): r2-cont needs v1 to rescore its candidates, which means loading two 20M models, and that is not acceptable on a phone. v2-20m must rescore with its own scores and beat v1 alone in LM mode. Pinyin post-training weakens r2-cont's LM ability, so it scores worse as its own prior than v1 does. Distillation from the 200M (same 12K vocabulary) may give generation and LM ability in one model, so the choice of v2-20m waits for the distillation line.
- **200M** is released too. If the 12K joint pretraining fails its evaluation, the fallback is the 200M base plus pinyin post-training (as r2-cont). That counts as a deviation and is recorded in the evaluation report.
- **800M** gets its pinyin ability either from post-training or from switching to joint pretraining. The choice follows the 200M evaluation (see the 800M plan's evaluation section).
- All three models use the 12K tokenizer. They share the pinyin data, `zh_search` and the Vime integration, and the larger models can serve as token-level distillation teachers for the 20M.
- The desktop models are not built for phones and get no Mac INT8 tests. Only FP32/FP16 accuracy and desktop latency are measured.

### Not released: v2 research record

| Work | Outcome | Record |
| --- | --- | --- |
| 20M three-task round 1 (`s1-task`/`s1-tok`) and round-2 retrain (`r2-base`) | superseded by, or indistinguishable from, `r2-cont` | [round-2 evaluation](../zh-CN/zh/reports/zh-pinyin-r2-20261114/evaluation.md) |
| 20M joint pretraining from scratch (group 3) | generation worse; 20M stays on continued training | [record](../zh-CN/zh/reports/zh-pinyin-pt-20261115/record.md) |
| zh-200m six arms (16K/24K/32K vocabulary, context 128/512, three seeds) | no effective contrast; kept as scaling, vocabulary and context findings | [judgement](../zh-CN/zh/reports/zh-200m-20261114/judgement.md) |
| Prediction step-0 scaling survey | 800M not deferred | [survey](../zh-CN/zh/reports/zh-predict-step0-20261115/survey.md) |

The six-arm checkpoints are not released: they are LM-only and cannot generate from pinyin.

### Still v1

The batched KV Core ML packages (v1 and v2), bucketed beam search and v1's LM generation mode are deployment updates of `vimeml-tiny-zh-v1`. The model weights have not changed, so they keep shipping under the v1 name. v2-20m reuses this runtime.

## Release gates

These are principles. The exact numbers and tests go into each model's confirmation plan, which is committed before its blind is opened.

1. **Pinyin generation is the primary metric.**
   - Measure it on the private benchmark and on the public set `ime-pinyin-zh-v1`.
   - Report full pinyin, mixed abbreviations and all-initials separately, each with rescoring on and off and context on and off.
   - The 20M is compared with the current online path (Rime 16 sentences + v1 rerank, with context) and must not regress significantly on full pinyin.
   - The desktop models are compared with v2-20m.
2. **Rerank guard.** `ime-standard-zh-v1-r1` full-pinyin Top-1 must not be significantly below v1. If a three-task model's own reranking regresses, the online reranker can stay v1, and the release notes say so.
3. **Prediction is descriptive.**
   - Report `ime-predict-zh-v1-r1` tracks A–D.
   - Compare the desktop models with v1 and the 200M default arm.
   - Prediction results do not decide whether a model ships.
4. **Latency.**
   - The 20M is measured on an iPhone. For reference, Vime measured v1's kvbatch-v3 INT8 package end to end, typing key by key (2026-11-19): the first candidate list, model rerank included, at p50/p95 22/38 ms on an iPhone 13 Pro and 15/36 ms on an iPhone 16 Pro Max, published within 60 ms for 99.1% and 99.9% of keys; only the 13 Pro past 40 typed letters misses the window, on 16.2% of keys. Sentence correction takes 196/177 ms p50. Load time, memory and full-sentence generation were not measured.
   - The desktop models get full-search p50/p95 measured on Windows in PyTorch (deviation, 2026-11-18: a desktop client would be a Windows client, so not a Mac; [report](reports/zh-desktop-latency-20261118/report.md)).
5. **One confirmation run.**
   - Each released model's candidate and scoring rule are fixed before its blind and public test split are opened, and the run is done once.
   - Settings tuned on development (λ, beam width and so on) are frozen at that point and not changed afterwards.

## Data compliance

The data requirements for the mainland China launch apply only to **v2-20m**.

- **export-r1 and export-r2 meet the same standard.** Both batches went through the same rule filters, term lists and spam-site removal (the site list is the union of both batches). Human and AI review only ever covered the review queue (about 3% of documents); most r1 documents were never read by a person either:
  - r1 kept a reviewed document only if every vote was keep (382K documents), and dropped unreviewed ones;
  - r2 has no review and drops every queued document, which is stricter than r1.
  So "r2 had no human review" is not a compliance difference.
- The 20M's current pretraining and pinyin data come from export-r1. Distillation may use r1 + r2, and a teacher trained on r2 is not a problem (decided 2026-11-16).
- Client-side filtering is handled by Vime and is not part of this repository. It is the backstop: rule filters have limited recall, and both batches may miss a little.
- The desktop models (200M, 800M) are not under this requirement.

## Final item: Chinese–Japanese–English 800M

The last item, after all three v2 models are final (added 2026-11-19). It is not part of the v2 release.

- **Scope**: 800M only, desktop experiments only. No 20M or 200M, nothing on phones, and no commitment to release.
- **Vocabulary**: starting from 32K. The 12K Chinese vocabulary cannot hold kana, Japanese kanji and English subwords; the exact size is set in its own plan.
- **Data gaps**:
  - Japanese: the current Japanese corpus is two orders of magnitude smaller than the Chinese one, so a large new export from FineWeb2 `jpn_Jpan` is needed; reading annotation has to scale to that size; cleaning rules are per language, with no Traditional-to-Simplified conversion for Japanese.
  - English: web text comes from FineWeb / FineWeb-Edu; short-message and chat text is missing.
  - Dialogue text is short in all three languages.
- **Evaluation**: Chinese and Japanese keep their Standard benchmarks; English needs a new public benchmark for prediction and correction.
- Data, training config and evaluation go into its own plan, committed before training starts.

## Open decisions

- ~~Final `vimeml-zh-v2-20m`~~: `colloq-c40`, confirmed on test 2026-11-23 and released the same day in `Voltline/vimeml-zh-v2`. The repository holds every v2 model in its own directory; 200M was added the same day after its confirmation (revision `0ec5fcb5`); 800M on 2026-11-24 after its own (revision `e5296ee8`). The colloquial post-training data includes non-commercial dialogue corpora (MMChat, Tieba) and an unlicensed one (Douban); the release lists them in `NOTICE.md`.
- ~~`vimeml-zh-v2-20m` update~~: `rs-p05` (new-word reuse, 10,000 updates on `colloq-c40`, same text), confirmed on the r2 tests 2026-12-08 and released the same day, replacing `20m/` in place (revision `f8c55208`); `colloq-c40` stays at revision `e5296ee8`. `RELEASE.json` keeps `source_commit` `efa9b17` for `source/` (inference code unchanged) and records the training code commit `1b8b948` for the 20m.
- `vimeml-zh-v2-20m` incremental stability update: `inc-kl-r2` (`r2-kl-w15-lr12`, 4,000 updates on `rs-p05`, same text) with consensus sliding decoding (default `cons_s7_cb06`, `cont_id = 37`), confirmed on the `r2` tests (second opening) and `Standard blind` on 2026-12-22 ([report](reports/zh-inc-kl-r2-confirmation-20261222/report.md)), cleared for Vime merge and `Voltline/vimeml-zh-v2` `20m/` update via `scripts/zh/deployment/update_hf_release_zh_v2_20m.py`.
- ~~Whether 200M uses joint pretraining or post-training~~: decided 2026-11-16, joint pretraining with its own rescoring (see the [evaluation report](reports/zh-200m-pinyin-eval-20261116/report.md)).
- The source of the 800M's pinyin ability, decided after the 200M evaluation and before 800M training starts.
- ~~Default beam width~~: decided 2026-11-19, beam 16 (significantly better than 12; the rest of the sweep is not run).
