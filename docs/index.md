# Documentation index

Primary documents are English; [Chinese documentation](zh-CN/index.md) mirrors them under `zh-CN/` at the same paths. Where a preregistered plan was registered in Chinese, the Chinese file is the registered text and the English page is a translation.

**Layout.** Each line keeps its documents, scripts and configs under its own folder: `docs/zh/`, `scripts/zh/`, `configs/zh/` for Chinese, `docs/ja/`, `scripts/ja/`, `configs/ja/` for Japanese, and `docs/multi/` for trilingual research documentation. Shared tools (the review pipeline, the GPU queue, Mac setup) are in `scripts/common/`; the `vimeml` package in `src/` serves both lines. Inside a line, documents split into `training/` (plans and training records), `benchmarks/`, `reports/<run>/`, `mac/` (Mac briefs) and `reference/`. Superseded scripts, configs and documents were removed on 2026-11-24; links to them point at commit `5263e659`.

**Current status (2026-12-06).**

- **Chinese.** `vimeml-zh-v2-20m` (`colloq-c40`) is released in [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2): test Top-1 51.4% on public pinyin and 42.3% on colloquial pinyin, against 31.0% for the shipped v1 path. In the Vime client it reranks and predicts by default; sentence generation is behind a development switch. vimeml-tiny-zh-v1 stays published on Hugging Face but is not a fallback in Vime.
  - `vimeml-zh-v2-200m` (desktop) passed its test confirmation on 2026-11-23: public pinyin 54.7%, Standard rerank 95.2%; released the same day in `200m/` of the v2 repository.
  - `vimeml-zh-v2-800m` (desktop): the second architecture (arch2) replaced the first on development (rescored Top-1 65.9% vs 65.3%, Standard level, prediction Top-3 0.360 vs 0.339). Confirmed on test 2026-11-24: 63.3% against the 200M's 54.7% (p 5e-5), full pinyin 88.7%, Standard rerank 95.3% ([report](zh/reports/zh-v2-800m-confirmation-20261124/report.md)); released the same day in `800m/` of the v2 repository.
- **Japanese.** `vimeml-ja-v6-20m` (`colloq-c40`) is released in [Voltline/vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6) and replaces V4.2 in Vime, with no fallback model; `vimeml-ja-v6-200m` is the desktop model. V4.2 epoch 20 / INT8 block-32 was the previous deployment; it replaced V2.1 `extend5` step 40,000, and V1 is the baseline. V4.4 measured the seed noise band; V4.5 distillation was withdrawn. The line resumes with [kana → text generation](ja/training/training-ja-gen-plan.md): one 20M model generates, reranks and predicts, and Vime merges its candidates with AzooKey's.
- **Trilingual (`vimeml-multi-v1`, research only).** Four `Arch2Decoder` runs completed offline training and unified `development` / `validation` evaluation (`multi-1b-32k`, `multi-200m-32k`, `multi-200m-32k-kd`, `multi-1b-48k`; test and blind splits unopened; local desktop latency deferred): see the [trilingual plan](multi/training/training-multi-v1-plan.md) and [evaluation report](multi/reports/multi-v1-eval-20261206/report.md).

## Model, data, and runtime

| Document | Scope |
| --- | --- |
| [Model card](../MODEL_CARD.md) | Architecture, intended use, releases, metrics, and limitations |
| [Data](ja/data.md) | Frozen Japanese corpora, cleaning, splits, and provenance |
| [Evaluation](ja/evaluation.md) | Fixed-pool scoring, statistics, and benchmark roles |
| [Core ML](ja/coreml.md) | Conversion, quantization, client contract, and V2.1/V4.2 measurements |
| [Artifact layout](artifacts.md) / [cross-platform exchange](artifact-exchange.md) | Local assets, Git collaboration, and ZIP transfer |

## Chinese line

### Releases and data

| Document | Scope |
| --- | --- |
| [vimeml-zh-v2 release scope](zh/release-zh-v2-plan.md) | `vimeml-zh-v2-20m` (mobile, released 2026-11-23, updated to `rs-p05` 2026-12-08, revision `f8c55208`), `vimeml-zh-v2-200m` and `vimeml-zh-v2-800m` (desktop), all 12K with pinyin generation; 200M six arms and 20M joint pretraining are research only; release gates; data compliance applies to 20M only |
| [vimeml-ja-v6 release scope](ja/release-ja-v6-plan.md) | `vimeml-ja-v6-20m` (phone, test-confirmed 2026-11-28, Mac / Vime handoff) and `vimeml-ja-v6-200m` (desktop, awaiting test confirmation and desktop latency), both 12K with kana generation; no 800M; numbering continues after V5; release gates |
| [vimeml-tiny-zh-v1 corpus](zh/data-zh-v1.md) | Frozen as export-r1 (2026-11-10): FineWeb2 cmn_Hani (21 shards) and LCCC; Traditional-to-Simplified, rule filter, spam-site removal, review queue |
| [Chinese tokenizer vocabulary probe](zh/reports/zh-v1-20261106/tokenizer-vocab.md) | Tokenizer-only comparison of 8K–32K Unigram vocabularies: 20M compares 8K and 12K; 16K–32K deferred to 200M |

### Benchmarks and confirmations

| Document | Scope |
| --- | --- |
| [Standard Chinese IME benchmark](zh/benchmarks/standard-ime-zh.md) | CrossWOZ/RiSAWOZ/KdConv, 2,901 items, full and abbreviated pinyin tracks, librime + rime-ice candidate pools |
| [Public pinyin-generation test set ime-pinyin-zh-v1](zh/benchmarks/pinyin-ime-zh.md) | Frozen 2026-11-14: CrossWOZ, RiSAWOZ, KdConv, CPED; 578/576 sentences, full, mixed and all-initials keys; screened against export-r1; test held back |
| [Prediction benchmark ime-predict-zh-v1](zh/benchmarks/predict-ime-zh.md) | Frozen 2026-11-11: CrossWOZ, RiSAWOZ, KdConv, CPED, 1,200 dialogues each; blind closed |
| [Public Chinese keyboard-typo set](zh/benchmarks/typo-ime-zh.md) | `ime-typo-zh-v1`: 578 public development sentences in clean, one-typo and two-typo full pinyin; candidate pool frozen from v1; LM vs task-mode display rule, @2 and clean false display, calibrated margin |
| [Blind confirmation plan](zh/benchmarks/confirmation-zh-v1-plan.md) / [baseline plan](zh/benchmarks/baselines-zh-v1-plan.md) | Preregistrations: `12k-fresh-s1` vs Rime on blind, run once; rime-ice, rime-ice + grammar, Luna Pinyin, Qwen2.5-0.5B, Qwen3-0.6B-Base as references |
| [Blind confirmation and baselines](zh/reports/zh-v1-20261111/blind-and-baselines.md) | Blind Top-1 93.8% vs Rime 72.3%: confirmed; ahead of Qwen2.5-0.5B (91.8%), Qwen3-0.6B (89.2%), rime-ice + grammar (82.2%), Luna Pinyin (68.9%) |
| [vimeml-zh-v2 test confirmation plan](zh/benchmarks/confirmation-zh-v2-plan.md) | Preregistration: v2-20m (`kd-cont`) vs the online path (Rime 16 + v1 rerank) on the public pinyin test split, with full-pinyin and Standard guards; v2-200m vs v2-20m; each run once. v2-20m passed on 2026-11-20 ([report](zh/reports/zh-v2-confirmation-20261120/report.md)); `colloq-c40` later replaced `kd-cont` as v2-20m; v2-200m passed on 2026-11-23: 49.1 → 54.7 (+343/−150, p 5e-5), Standard net +21 over v1 (p 0.002) ([report](zh/reports/zh-v2-200m-confirmation-20261123/report.md)); v2-800m (amendment) passed on 2026-11-24: 54.7 → 63.3 against v2-200m (+429/−134, p 5e-5), Standard net +22 over v1 (p 0.002) ([report](zh/reports/zh-v2-800m-confirmation-20261124/report.md)) |
| [Colloquial candidate test confirmation plan](zh/benchmarks/confirmation-zh-colloq-plan.md) / [result](zh/reports/zh-colloq-confirmation-20261123/report.md) | Preregistration: colloq-c40 vs `kd-cont` on the colloquial pinyin test split, with public pinyin (second use), full-pinyin and Standard guards. Passed 2026-11-23: colloquial 39.0 → 42.3 (+217/−69, p 5e-5), public 49.1 → 51.4; c40 becomes v2-20m |
| [rs-p05 test confirmation plan](zh/benchmarks/confirmation-zh-newword-reuse-plan.md) / [result](zh/reports/zh-newword-reuse-confirmation-20261208/report.md) | Preregistered 2026-12-08 before the r2 tests were built: `colloq-c40` → `rs-p05` (new-word reuse); H1 new-word test version B rescored Top-1, guards r2 colloquial test, r2 public pinyin test, new-word test o. Passed 2026-12-08: new-word B 24.7 → 31.2 (+6.4, +74/−14, p = 5e-05), all three guards pass (colloquial r2 +0.5, public r2 +0.3, original o +0.7); `rs-p05` becomes `vimeml-zh-v2-20m`, released on Hugging Face 2026-12-08 (revision `f8c55208`) |

### 20M line: v1 to v2-20m

| Document | Scope |
| --- | --- |
| [vimeml-tiny-zh-v1 experiment plan](zh/training/training-zh-v1-plan.md) | Preregistration: eight arms at 22.4B characters, fresh data vs 5 vs 20 epochs crossed with 8K vs 12K, three seeds of 12K fresh |
| [vimeml-tiny-zh-v1 training record](zh/reports/zh-v1-20261110/training.md) | All eight arms completed; final-checkpoint BPC and the memorization probe |
| [vimeml-tiny-zh-v1 IME benchmark and judgement](zh/reports/zh-v1-20261110/ime-benchmark.md) | Development full-pinyin Top-1 93.3%–94.4% vs 68.8% for Rime; no contrast effective, defaults apply (fresh data, 12K) |
| [zh three-task round-2 training](zh/reports/zh-pinyin-r2-20261114/training.md) / [evaluation](zh/reports/zh-pinyin-r2-20261114/evaluation.md) | Continue (60k) and restart (90k) arms on the v2 pinyin stores. Private-benchmark generation Top-1 29.9% beats Rime 16 + v1 rerank (26.0%, p 5e-5); rerank −24 on Standard and prediction −2.8 Top-3 vs v1; KV generation p50 92 ms on CPU. Public recheck: +8.0 overall, but −4.0 on full pinyin (p 0.02), so route by input kind |
| [zh three-task arm 3: joint pretraining](zh/reports/zh-pinyin-pt-20261115/record.md) | 2026-11-15 20M trained from scratch with pinyin mixed into pretraining: rerank only −4 (n.s.), prediction +1.1 over r2-cont, but generation −2.2 private and 37.8% vs 39.6% public; joint pretraining does not suit the 20M, keep continuation |
| [Inference-time rescoring for pinyin generation](zh/reports/zh-pinyin-rescore-20261115/report.md) | Rerank the generated top 10 by genScore + 1.6 × v1 LM score: r2-cont 29.9% → 36.4% private, 39.5% → 51.3% public; full pinyin now significantly above production (+4.2 public), so no routing by input kind |
| [Beam-width sweep for Vime's pinyin search](zh/reports/zh-pinyin-beam-20261115/report.md) | v1 LM mode with context, beam per key position: Top-1 at beam 16/12/8/4 is 52.5/51.6/49.1/44.1 public, 33.6/32.9/32.0/29.2 private; every drop significant, loss on abbreviated input; default stays 16; v1 rescoring adds nothing in this mode |
| [v2-20m distillation plan](zh/training/training-zh-kd-plan.md) | The 12K joint-pinyin 200M as teacher, online distillation into the 20M (α 0.5, T 1); arms kd-base and kd-cont; decided by self-rescored Top-1 against v1 |
| [Development evaluation of the distillation arms](zh/reports/zh-kd-eval-20261117/report.md) | 2026-11-17 self-rescored public pinyin Top-1: kd-cont 54.8 (+2.1 over v1, p = 0.041, pass), kd-base 53.9 (+1.2, n.s.); Standard ties v1; prediction still below v1 (A Top-3 25.6 vs 27.6); private set agrees, full pinyin +4.4 over production v1; kd-cont is the v2-20m candidate |
| [Development evaluation of the round 3 distillation arms](zh/reports/zh-kd-r3-eval-20261117/report.md) | 2026-11-17 self-rescored public pinyin Top-1: r3-plain 54.8, r3-data 54.7, r3-ctrl 54.6 tie kd-cont (54.8), r3-alpha (α 0.9) 53.5 is significantly lower; prediction A Top-3 25.8–26.5, below v1's 27.6; Standard ties v1; kd-cont stays the v2-20m candidate, round 4 swaps in the 800M teacher |
| [Keyboard typo plan](zh/training/training-zh-typo-plan.md) | New `typo` pinyin kind (26-key edits on public text), task-mode scoring against the typed keys, per-export calibration, public `ime-typo-zh-v1` benchmark; 20M with/without arms; result 2026-11-19: the arm does not pass, LM rule kept ([report](zh/reports/zh-typo-eval-20261119/report.md)) |
| [v2-20m colloquial plan](zh/training/training-zh-colloq-plan.md) | Continue `kd-cont` with screened colloquial text (export-r1 chat paragraphs, Douban, MMChat, Tieba) via `[[data.extra]]`; arms ctrl / c10 / c20 / c10-hard (colloquial on cross-entropy alone); decided by the colloquial pinyin set `ime-pinyin-zh-colloq-v1` against ctrl, gated on public pinyin and Standard |
| [20M Arch2 Loop Transformer ablation](zh/reports/loop20m-ablation-20261130/record.md) | 2026-11-30 exploratory eight-arm Arch2 + Loop Transformer ablation (`a0`–`a7`, 50% Stage-1 + 45K KD, development only, non-deployed): narrow-deep `a1_deep_l18` matches `ref-kd-base` (53.8 vs 53.9, Standard 93.61%), looped arms give no quality advantage over `a1`, cross-loop KV reuse (`a7`) works in PyTorch CUDA, and E1 traces KD Predict regression to mid-sequence `EOS -> BOS` (`single_bos_nl` recovers 15.6%–16.2%) |
| [Loop20M-v2 architecture and research plan](zh/training/training-zh-loop20m-v2-plan.md) | Drafted 2026-12-04, revised 2026-12-06 before training: unshared narrow-deep main line (`b0_arch2_l12`, `a1_deep_l18` anchor) with one looped dual-exit probe (`b2`), random-weight `kvbatch-v5` device probe before training, Stage 3 hard-negative SimPO on deployed `c40` first with the deployed score as reward, per-token β baseline for the fewer-token bias, 2 seeds per confirmed architecture, new frozen r2 colloquial and public pinyin test splits, and iPhone 13 Pro memory/latency/cold-load gates; Japanese stays on v6 |
| [New-word slot-replacement augmentation plan](zh/training/training-zh-newword-plan.md) | Drafted 2026-12-06 before training: continue `colloq-c40` with jieba-tagged name/place/organization/term slots replaced by class-matched words (synthetic names, rare corpus words; held-out words for evaluation), same new word in context, plain and pinyin samples, `ce_only`; arms `nw-ctrl` / `nw-s10` / `nw-s20` (10K updates) + seed 2; primary is a new-word development set (no context / mentioned before), guarded by original sentences, colloquial and public pinyin development, and a homophone-noise lexicon run on the local Vime replica; model swap only, no client change. Result: primary A+B rescored Top-1 gained +1.6 / +2.4 points over `nw-ctrl` (p = 0.0073 / 0.00065), but `nw-s10` dropped 0.9 points on original sentences and `nw-s20` dropped 0.9 / 0.6 / 0.6 points on Guards 1–3 (all > 0.5 points); plan closed |
| [Lexicon-prompted post-training plan](zh/training/training-zh-lexicon-plan.md) | Drafted 2026-12-07 before training (follow-up to Section 5.5 of the new-word plan): keep the 12K vocabulary and model fixed; inject up to 6 keystroke-matched lexicon candidates via `\x1e...\x1e` before context for both task and LM heads; mix `slot_hit` / `real_hit` / distractor-only `noise_only` (`ce_only`); arms `lex-p15` / `lex-p25` (vs `nw-ctrl`) + seed 2; primary is `newword` A+B rescored Top-1 under a 1,000-word `newword-userdb`, guarded by empty-prompt `o`/colloquial/public, cluster homophone-noise runs, and local `vime_sim`. Result: prompted A+B reached `28.5%` / `29.7%` (`+13.9` / `+15.1`, hit `+40.9` / `+42.2`, `p = 5e-05`), but both arms failed Guard 4a homophone-noise checks (`colloq-noise` −8.0 / −8.2 pts, `newword` `o` −4.9 / −4.9 pts); plan closed |
| [New-word reuse augmentation plan](zh/training/training-zh-newword-reuse-plan.md) | Drafted 2026-12-07 before training (follow-up to the slot plan, whose gains sat in context reuse while Guards failed): slot mode with `reuse = true` takes loss only after a new word's first occurrence (pinyin targets on later occurrences with the first in context; plain windows with `first` past it), in-paragraph and same-class partner-sentence reuse, `PER` / `LOC` / `ORG` only; arms `rs-p05` / `rs-p10` vs `nw-ctrl` + seed 2; primary is new-word set B rescored Top-1, same Guards 1–4. Result: `rs-p05` and `rs-p05-s2` hit `30.7%` / `31.1%` on B (`+6.0` / `+6.4`, hit `+15.7` / `+18.4`, `p = 5e-05`) and passed Guards 1–3 (`rs-p10` failed Guard 1 by −0.6 pts); Guard 4 on the local Vime replica with the noise lexicon passed (+0.11 / −0.18 pts, 2026-12-08); passed r2 test confirmation 2026-12-08 ([report](zh/reports/zh-newword-reuse-confirmation-20261208/report.md)) |
| [Long context and recent-word memory plan](zh/training/training-zh-context-memory-plan.md) | Drafted 2026-12-08 (research; phases preregistered before training): keep the 128-token window; Phase 0 measurements (Vime context source and overflow handling, 5.5 noise match share, Mac prefix latency); Phase 1 let Vime pass more than 64 characters, judged on a distance-bucketed reuse set with `rs-p05` at 64 / 96 / 150 characters; Phase 2 a stable on-device memory of recently committed low-frequency words as a prompt head (`mode = "memory"`, `mem-p10` / `mem-p20` from `rs-p05`), guarded by unrelated-memory and empty-memory runs |

### Desktop models: 200M and 800M

| Document | Scope |
| --- | --- |
| [Prediction benchmark and desktop roadmap](zh/benchmarks/predict-zh-plan.md) | Preregistration: `ime-predict-zh-v1`, a public-model scale probe, then gated 200M and 800M desktop models |
| [Prediction step-0 scaling survey](zh/reports/zh-predict-step0-20261115/survey.md) | Qwen2.5 0.5B/1.5B/3B rise monotonically on all four tracks, 3B vs 0.5B track A Top-3 +7.18; v1 and zh-200m are significantly below 0.5B; 800M not deferred |
| [zh-200m training plan](zh/training/training-zh-200m-plan.md) | Preregistration: d1024, 16K/24K/32K at context 512 plus a 24K context-128 control, three 24K seeds |
| [zh-200m training record](zh/reports/zh-200m-20261113/training.md) | All six arms finished 2026-11-13; web BPC 3.8251–3.9153 vs 4.3533 for zh-v1; window-index, context-cap, and batch-policy fixes |
| [zh-200m prediction and rerank judgement](zh/reports/zh-200m-20261114/judgement.md) | Track A Top-3 0.2999–0.3164 (seed range 0.0165); no contrast effective, defaults apply (24K, context 512); rerank gate passed; Top-1 verbatim-in-training rate no higher than 20M |
| [Development evaluation of the 12K joint-pinyin 200M](zh/reports/zh-200m-pinyin-eval-20261116/report.md) | 2026-11-16 public pinyin Top-1 58.8% rescored with its own prior (v1 52.7, +6.2; 57.3 with the v1 prior); Standard full Top-1 95.2 vs 93.6 (p = 0.0002); best on all four prediction tracks; 200M stays on joint pretraining with its own scores; r2-cont self-rescored only +0.8 over v1 (n.s.), v2-20m waits for distillation |
| [Desktop latency, PyTorch on Windows](zh/reports/zh-desktop-latency-20261118/report.md) | 2026-11-18/19: full pipeline (search + rescoring) p50/p95 with CUDA graphs in FP16: 200M 83/205 ms, kd-cont 34/68, v1 32/63; FP16 halves the 200M, graphs carry the 20M |
| [zh-800m training plan](zh/training/training-zh-800m-plan.md) | Preregistration: d1536/L27, 784M parameters, 12K tokenizer, context 512; all of export-r1 + export-r2 in one pass, LCCC 2%, 2048 windows per update |
| [zh-800m arch1 evaluation](zh/reports/zh-800m-eval-20261120/report.md) | 2026-11-20, development only: prediction track A Top-3 0.3394 (200M 0.3164), rescored pinyin Top-1 65.3% (200M 57.3%, v1 LM mode 52.6%), Standard net +26 over v1; no long verbatim recall |
| [zh-800m arch2 evaluation and decision](zh/reports/zh-800m-arch2-eval-20261123/report.md) | 2026-11-23, development only: rescored pinyin Top-1 65.9% vs arch1 65.3% (p 0.49), Standard 94.99% vs 95.40% (net −6, p 0.29), so arch2 replaces arch1; prediction track A Top-3 0.3604 vs 0.3394 (p 5e-5); BPC lower at all 20 milestones |
| [vimeml-zh-v2-800m test confirmation](zh/reports/zh-v2-800m-confirmation-20261124/report.md) | 2026-11-24, passed: self-rescored Top-1 63.3% against v2-200m's 54.7% (+429/−134, p 5e-5), full pinyin 88.7%, all initials 38.0%; Standard rerank 95.3%, net +22 over v1 |
| [zh-800m second architecture (arch2)](zh/training/training-zh-800m-arch2-plan.md) | Formal training at k = 4 with arch1's LR (3e-4 → 3e-5, set by the precheck control round): d1792/L23, Q 28 × 64 + KV 7 × 64 (GQA), RoPE, QK-norm, 777M parameters; paragraph windows packed into rows of 2048 with per-segment causal masks, same data and order as arch1, updates 4× larger (set by a 200M precheck; 8× not tried), no FP8; locate the bottleneck (communication/host/compute) first; target one pass under 1.5 days at no loss of quality |
| [zh-800m arch2 1-D varlen speed path](zh/reports/zh-800m-arch2-speed-20261129/report.md) | 2026-11-29 execution speedup (`train-zh800m-arch2-k4-varlen.toml`): strided sharing + `bucket_multiplier = 64` (64.1 h → 48.4 h), then 1-D varlen Triton kernels across 36 static buckets (0 recompiles), optional `VIMEML_STAGE_DIR` local read staging, and bidirectional standard checkpoint compatibility; two-milestone verification (29,975 updates) at 0.301 s/update (25.1 h projected pure training), FP32 web/chat/probe BPC within −0.0013 / +0.0008 / −0.0012 of the unfused baseline |

### Core ML and deployment

| Document | Scope |
| --- | --- |
| [Mac results check and iOS release](zh/reports/zh-v1-20261111/ios-release.md) / [Core ML report](zh/reports/mac-20261111/zh-v1-coreml.md) | INT8 b32 vs FP32 +2/−1 full pinyin; about 1.3× V4.2 on the Mac; Hugging Face release |
| [zh-v1 batched KV decoding on Core ML](zh/reports/mac-20261115/zh-v1-kvbatch.md) | 2026-11-15: one call advances a whole beam bucket; INT8 flex B 1..16 within 4.8e-5 of stateless INT8; M3 Mac p50 B=16 3.35–3.76 ms, B=8 2.69–2.92 ms; beam search equals the stateless-INT8 search 125/125; added to the Hugging Face release copy; iPhone not yet measured |
| [zh-v1 batched KV decoding v2 on Core ML](zh/reports/mac-20261115/zh-v1-kvbatch-v2.md) | 2026-11-15: read-only caches, multi-token prefill and a scored head; `unified-scored` chosen: one package for prompt and decode (no chunk package), Core ML footprint ~40 MiB as v1, T=1 graphs ≥200 MiB; M3 Mac p50 B=16 ≤4.4 ms, search p50 79 ms; search equals v1 125/125; added to the Hugging Face release copy; iPhone not yet measured |
| [zh-v1 sentence scoring on Core ML (sequence head)](zh/reports/mac-20261116/zh-v1-kvsequence.md) | 2026-11-16: log-prob of a given token at every new position, so a batch of up to 16 known continuations is one call; alignment max 3.34e-5; M3 Mac B=16 T=16 one call 17.5–18.4 ms vs 54.5–62.2 ms for 16 decode calls (3.1–3.4×); memory grows with T (T ≤ 8 as `unified-scored`, T=16 +9 MiB, T=64 +63 MiB), cap T at 8 or 16 per call; fixture ranking equals FP32 8/8; an extra resource, search keeps `unified-scored`; added to the Hugging Face release; iPhone not yet measured |
| [zh-v1 batched KV v3 on Core ML (shared prefix, one package)](zh/reports/mac-20261118/zh-v1-kvbatch-v3.md) | 2026-11-18: one multifunction INT8 package (`logits`, `scored`, `score`, 23.1 MB, one weight copy), prompt passed once as a shared prefix, scoring returns target log-probs only; INT8 gate max 4.15e-5; search equals v2 125/125; M3 Mac B=16 decode 2.9–3.3 ms (v2 3.0–3.9), scoring T=16 16.1–17.1 ms (sequence 17.2–17.8); memory peak 18.5/31.4/56.8 MiB at T 16/32/64 vs 40.5/70.2/150.0 for stateless + v2 + sequence, ~4.5 MiB retained vs 16–57; 4 vocab chunks rejected (higher peak, +5.3 MB); stateless package can go after a device check; added to the Hugging Face release; iPhone not yet measured |
| [zh-v1 Neural Engine probe (step 0)](zh/reports/mac-20261118/zh-v1-ane-probe.md) | 2026-11-18: no-go. M3 Mac, FP16 fixed-shape graphs over the v3 inputs. Scoring on the ANE is 6.9–7.4× faster than v3 INT8 on CPU (B16×T16 2.18 vs 16.11 ms), and decode is 1.4–2.0× faster. Blocker: the process peak reaches ~150 MiB at model load (v3: 15.8 MiB). Top-1 132/133; the one miss is an FP32 near tie (0.033 nats). Flipped pairs 41 vs v3's 92. Per-block INT8 does not run on the ANE. First ANE compile takes 14–44 s. FP16 on CPU keeps 124 MiB resident |
| [zh batched KV v4 on Core ML (`prefix` function, FP16 KV)](zh/reports/mac-20261120/zh-kvbatch-v4.md) | 2026-11-20: v3 plus a `prefix` function without the head; `fp32kv` chosen; iPhone 16 Pro Max `score>prefix` +7.5 MB steady vs +34.8 MB for `score>scored` (the ~27 MB comes with the second head function and returns once `scored` is loaded, so `scored` loads lazily); prefix 48 tokens 4.60 → 3.60 ms, one token 1.93 → 1.25 ms; search equals v3 125/125; FP16 KV rejected (no lower peak, slower step), FP16 compute failed alignment; added to the Hugging Face release |
| [vimeml-zh-v2-20m on Core ML and in Vime](zh/reports/mac-20261121/zh-v2-20m.md) | 2026-11-21, `kd-cont`: stateless and KV v4 INT8 packages, task-mode search gate, Vime integration; iPhone 13 Pro / 16 Pro Max Rime rerank p50 4.1 / 3.0 ms, one-shot generation 91 / 59 ms, peak 75 / 63 MB |
| [loop20m Arch2 / Loop Core ML & dual-iPhone study](zh/reports/mac-20261130/zh-loop20m-coreml.md) | 2026-11-30 exploratory evaluation across 5 representatives (`a0`, `a1`, `a2`, `a4`, `a7` vs `v2_c40`, non-deployed): Core ML deduplicates tied loop weights (~24.3–24.9 MiB) and 5/5 pass INT8 gates (`a1`/`a7` `125/125` 125-case rescored Top-1; `a0` `121/125`), yet looped arms run 36%–61% slower and reach `107.3 MiB` peak on iPhone 13 Pro (`a1_deep_l18` matches `v2_c40`'s `85.0–88.6 MiB` peak, Arch2 cold load `0.77–1.75 s`) |

Mac briefs, the task descriptions handed to the macOS session (each report above answers one):

| Brief | Task |
| --- | --- |
| [zh-v1 Core ML](zh/mac/mac-zh-v1-coreml.md) | Convert and quantize vimeml-tiny-zh-v1 with the V4.2 recipe; Mac and iPhone measurements |
| [zh-v1 batched KV](zh/mac/mac-zh-v1-kvbatch.md), [v2](zh/mac/mac-zh-v1-kvbatch-v2.md), [sequence head](zh/mac/mac-zh-v1-kvsequence.md), [v3](zh/mac/mac-zh-v1-kvbatch-v3.md) | Successive KV-cache packages for bucketed beam search and sentence scoring |
| [zh batched KV v4](zh/mac/mac-zh-kvbatch-v4.md) | `prefix` function and FP16-KV variants, driven by iPhone memory profiles |
| [zh-v1 Neural Engine probe](zh/mac/mac-zh-v1-ane-probe.md) | Step 0: whether the ANE is worth a deployment path for the 20M models |
| [vimeml-zh-v2-20m](zh/mac/mac-zh-v2-20m.md) | Core ML build of `kd-cont` and task-mode integration in Vime |
| [vimeml-zh-v2-20m colloq-c40](zh/mac/mac-zh-v2-20m-colloq.md) | Rebuild with c40 weights and swap in Vime; includes the 2026-11-23 Mac result and its search-gate deviation (122/125) |
| [vimeml-zh-v2-20m candidate rs-p05](zh/mac/mac-zh-v2-20m-rs-p05.md) | New-word reuse winner, Core ML built and aligned on the Mac before test confirmation (2026-12-08): alignment max 3.8e-5, search displayed top 1 124/125 (gate 123), latency equal to c40; Vime branch test passed (fixture 123/125, 13 Pro and 16 Pro Max equal to c40, no code change), merged only after test confirmation; confirmation passed and released 2026-12-08 |
| [loop20m Core ML & Vime comparison](zh/mac/mac-zh-loop20m.md) | Convert, align, and screen 5 representative 20M Arch2 / Loop models (`a0`, `a1`, `a2`, `a4`, `a7`) for dual-iPhone comparison |

## Japanese line

| Document | Scope |
| --- | --- |
| [V1 training](ja/training/training.md) | Original baseline and reproducibility |
| [V2 training](ja/training/training-v2.md) / [V2 design](ja/training/plan_v2.md) | Architecture, tokenization, cropping, and schedules |
| [V3 experiments](ja/training/plan_v3.md) | Adaptation and joint retraining; no stable replacement advantage |
| [V4 training](ja/training/training-v4.md) | Fixed 8K architecture, A/B schedules, results, and recovery |
| [V4 post-training](ja/training/posttraining-v4.md) / [conversion data](ja/training/data-v4-c1.md) | C1/C1r2 experiments, frozen data, conditional scoring |
| [V4.1 joint pretraining](ja/training/training-v41.md) | Sixteen-epoch LM/chat/conversion experiment |
| [V4.2 LM/chat pretraining](ja/training/training-v42.md) | Twenty-epoch LM/chat experiment; the deployed release |
| [V5 scale-up pretraining](ja/training/training-v5.md) | d512/L8 (28.4M) vs V4.3: LM BPC −0.10, IME Top-1 unchanged; not deployed |
| [WSD schedule runs](ja/training/training-wsd.md) | V4.2 and V5 for 50 epochs with warmup-stable-decay: best BPC at each size, IME Top-1 unchanged; not deployed |
| [V4.4 ablation plan](ja/training/training-v44-plan.md) / [results](ja/training/training-v44.md) | Six-arm single-factor ablation: no treatment effective; Standard seed band 501–523 (SD 9.5); exploratory 4-seed ensemble 535 |
| [V4.5 distillation plan](ja/training/training-v45-plan.md) | Withdrawn 2026-11-25, never run; replaced by the 200M teacher in the generation plan |
| [Generation line plan (ja-gen)](ja/training/training-ja-gen-plan.md) | 2026-11-25, stages 0–1 registered: new public set `ime-kana-ja-v1` (test sealed), pool coverage, Sudachi/UniDic-agreed readings, 12K tokenizer; then 20M post-training, 200M teacher and distillation, colloquial post-training, confirmation, Vime merge |
| [ja-gen stage 0](ja/reports/ja-gen-stage0-20261125/report.md) | `ime-kana-ja-v1` frozen (600 + 600); of 98 Standard development pool misses, N-best 100 recovers 40, 58 need generation; V4.2 lenient Top-1 85.2 on the new development set |
| [ja-gen stage 2.1](ja/reports/ja-gen-stage2-20m-20261127/report.md) | 20M reading post-training kept: four-seed lenient Top-1 87.17 on `ime-kana-ja-v1` development (V4.2 85.2, LM control 85.79); Standard reranking 504.5 (LM control 515.25) |
| [ja-gen stage 2.2](ja/reports/ja-gen-stage2-200m-20261128/report.md) | 200M joint reading pretraining: lenient Top-1 89.33 on `ime-kana-ja-v1` development and 89.67 on `ime-kana-ja-colloq-v1` development, Standard reranking 517; colloquial baselines of the 2.1 arms |
| [ja-gen stage 2.3](ja/reports/ja-gen-stage2-kd-20261128/report.md) | 20M distillation from the 200M, four seeds: main arm lenient Top-1 88.50 on `ime-kana-ja-v1` development (four-seed mean 87.92), Standard reranking 514 (mean 512.00); pass, λ frozen at 1.6, 3.3 starts from kd-cont |
| [ja-gen stage 3.3](ja/reports/ja-gen-stage3-colloq-20261128/report.md) | 20M colloquial post-training (ctrl / c40 / c40-p85 from kd-cont): colloquial development lenient Top-1 88.83 / 88.83 / 89.17 against kd-cont 89.17; kd-cont kept. c40 raises kana development exact Top-1 by 16 items over ctrl (p 0.002); 3.4 seed replicas registered |
| [ja-gen stage 3.4](ja/reports/ja-gen-stage3-seeds-20261128/report.md) | Colloquial post-training seed replicas: kana development exact Top-1 four-seed mean c40 73.25 against ctrl 71.21 and kd-cont 71.33 (4/4 seeds), lenient Top-1 and Standard guards hold; colloq-c40 (s1) goes to stage 4 |
| [ja-gen test confirmation plan](ja/benchmarks/confirmation-ja-gen-plan.md) / [result](ja/reports/ja-gen-confirmation-20261128/report.md) | Preregistration: colloq-c40 vs the V4.2 deployment on ime-kana-ja-v1 test, H2 exact Top-1 vs kd-cont, kd-cont guards on kana and colloquial test. Passed 2026-11-28: kana test lenient Top-1 85.00 → 88.00 (+30/−12, p 0.0024); H2 +3 not significant; c40 becomes vimeml-ja-v6-20m |
| [vimeml-ja-v6-200m test confirmation plan](ja/benchmarks/confirmation-ja-v6-200m-plan.md) | Preregistration: 200M (`47721ddd…`) vs the V4.2 deployment on kana test lenient Top-1 (H1), guards not below `vimeml-ja-v6-20m` on kana and colloquial test, H2 above the 20M in fixed sequence (claim only); baselines are the 20M confirmation run-01 rows; second use of both test splits, run once |
| [vimeml-ja-v6-200m test confirmation result](ja/reports/ja-v6-200m-confirmation-20261128/report.md) | Pass (run-01): kana test lenient Top-1 V4.2 510 → 200M 536 (+26, p 0.00095); guards vs v6-20m +8 kana (p 0.15), +3 colloquial (p 0.69); H2 not passed, no claim that the 200M beats the 20M; figures recomputed from per-row files |
| [vimeml-ja-v6-20m Mac / Vime handoff](ja/mac/mac-ja-v6-20m.md) | Stage 5: Core ML stateless INT8 and batched KV v4 from the c40 bundle with the Chinese tools; Japanese search check of generation, merged-list scores and the full AzooKey + generation flow (gates fixed before results: display top 1 ≥ 123/125); Vime replaces V4.2, shows the reranked AzooKey list first and merges generation after a pause; handoff ZIP 2026-11-28 |
| [vimeml-ja-v6 desktop latency](ja/reports/ja-v6-desktop-latency-20261128/report.md) | Windows PyTorch, 600 kana development items: 200M graph FP16 rerank 19/31 ms, full flow 115/280 ms (p50/p95), CPU 2.0/4.2 s; 20M graph FP16 13/16 and 50/94 ms; FP16 and FP32 displayed top 1 equal on 600/600; gate 4 met |
| [vimeml-ja-v6-20m Mac / Vime result](ja/reports/mac-20261128/ja-v6-20m.md) | Stage 5 passed 2026-11-28: alignment passes; displayed top 1 124/125 for scores and pipeline on Mac and in Vime Swift (gate 123); 13 Pro reranked list 95/95 keys within 60 ms (p50 24.8 ms); full flow after pause 13 Pro p50 121 ms; deviations: merged-list score diff 2.04 vs about 0.6 (judged on top 1), export graph-check atol |
| [IME error decomposition](ja/reports/analysis-20261021/ime-errors.md) | Remaining Top-1 errors: candidate-pool misses, notation variants, few semantic errors |
| [Training-free rescoring](ja/reports/analysis-20261021/rescoring.md) | PMI, length and engine-score fusion; none passes held-out tracks |

### Japanese benchmarks

| Document | Scope |
| --- | --- |
| [Standard IME](ja/benchmarks/standard-ime.md) / [initial comparison](ja/benchmarks/standard-ime-results-20261008.md) | Source splits, AI review, candidate export, reference-set consumption |
| [IME metrics v2](ja/benchmarks/metrics-v2.md) | Notation-lenient and pool-conditional Top-1, author-cluster tests, decision rule, track roles |
| [Standard v2 blind](ja/benchmarks/standard-ime-v2-blind.md), [homophone challenge](ja/benchmarks/homophone-ime.md), [incremental prototype](ja/benchmarks/incremental-ime.md), [candidate export v2](ja/benchmarks/candidates-v2-handoff.md) | Frozen confirmation, written-text homophone, and segmented-input tracks; the first two are consumed |
| [Confirmation plan v2](ja/benchmarks/confirmation-v2-plan.md) / [results](ja/benchmarks/confirmation-v2-results-20261021.md) | V2.1 → V4.2 +22 on blind, author-cluster p = 0.0508: not confirmed. V4.3 → V5 +18 on homophones (Holm p = 0.025) |
| [Seed-ensemble replication](ja/benchmarks/ensemble-replication-v2-results-20261105.md) | Four-seed ensemble beats V4.2 on blind 619 vs 598 (p = 0.0012), replicated; homophones +7, not significant |

## Trilingual line (multi, research)

| Document | Scope |
| --- | --- |
| [vimeml-multi-v1 plan](multi/training/training-multi-v1-plan.md) | Research-only `Arch2Decoder` 1B (`32K`/`48K`) and 200M (`32K` CE & `1B -> 200M` KD) across ZH / JA / EN: paired 1-epoch raw-document mixtures (`v32768` 163.35B, `v49152` 154.26B), dual Unigram tokenizers, `ja-gen-export-v2`, `en-export-v1`, `en-colloq-v1`, frozen `ime-en-v1`, natural code-switching anchors |
| [vimeml-multi-v1 development evaluation](multi/reports/multi-v1-eval-20261206/report.md) | 2026-12-06, development and validation only (test/blind unopened; desktop latency deferred): 4/4 runs complete; 32K `200M -> 1B` scaling (`zh_pinyin` 58.22 → 63.73%, `ja_kana` 89.83 → 91.00%, `en` KSR 62.27 → 67.15%); `200M KD` recovers 10.3%–28.6% loss gap & lifts `zh_pinyin` +1.97 pt with slight JA/EN dev dip; `48K` vs `32K` compresses 4.7%–6.6% and lifts JA gen-only (+3.84/+4.67 pt) while trailing on `zh_pinyin` (−0.96 pt) |

## Experiment records

| Experiment | Records |
| --- | --- |
| V2 family | [Summary](ja/reports/v2-summary.md) |
| V2 data/model preparation | [Tokenizer](ja/reports/v2-20261007/tokenizer.md), [architecture](ja/reports/v2-20261007/model.md), [token store](ja/reports/v2-20261007/token-data.md), [prefix crop](ja/reports/v2-20261007/prefix-crop.md) |
| V2.0 | [Environment](ja/reports/v2-20261007/environment.md), [evaluation](ja/reports/v2-20261007/evaluation.md) |
| V2.1 restart1 | [Plan](ja/reports/v2-20261007/v21-plan.md), [throughput](ja/reports/v2-20261007/v21-performance.md), [interrupted predecessor](ja/reports/v2-20261007/v21-recovery.md), [evaluation](ja/reports/v2-20261007/v21-evaluation.md) |
| V2.1 extension | [Training and selection](ja/reports/v2-20261007/v21-extend.md) |
| Historical expanded IME set | [Construction](ja/reports/v2-20261007/ime-3000-handoff.md), [initial evaluation](ja/reports/v2-20261007/expanded-ime-evaluation.md), [label/error audit](ja/reports/v2-20261007/label-error-audit.md) |
| V2.1 Apple deployment | [Core ML](ja/reports/mac-20261008/v21-coreml.md), [quantization review](ja/reports/mac-20261008/v21-quantization-review.md), [iPhone measurements](ja/reports/mac-20261008/v21-iphone.md), [KV cache](ja/reports/mac-20261009/v21-kv-cache.md) |
| V3 A / B | [A evaluation](ja/reports/v3-20261008/a-evaluation.md), [B plan](ja/reports/v3-20261008/b-plan.md), [B evaluation](ja/reports/v3-20261008/b-evaluation.md) |
| V4-a preparation | [Tokenizer and vocabulary comparison](ja/reports/v4-20261014/tokenizer.md), [8K token data and windows](ja/reports/v4-20261014/token-data.md), [fixed architecture](ja/reports/v4-20261014/model.md) |
| V4 base LM | [A continuation](ja/reports/v4-20261015/evaluation.md), [B twelve-epoch cosine](ja/reports/v4-20261015/b12cosine-evaluation.md) |
| V4 conversion post-training | [C1r2 data revision and diagnostics](ja/reports/v4-20261016/c1r2.md) |
| V4.1 joint pretraining | [Results summary](ja/training/training-v41.md), [complete evaluation](ja/reports/v41-20261016/evaluation.md) |
| V4.2 LM/chat pretraining | [Results summary](ja/training/training-v42.md), [complete evaluation](ja/reports/v42-20261020/evaluation.md), [fixed reference and regressions](ja/reports/v42-20261020/reference-regressions.md) |
| V4.2 Apple deployment | [Core ML, INT8 and Mac measurements](ja/reports/mac-20261020/v42-coreml.md); Mac briefs for [V4.2](ja/mac/mac-v42-coreml.md) and [V4.3](ja/mac/mac-v43-coreml.md) |
| External Japanese LMs | [TinySwallow](ja/reports/v4-20261016/external-1p5b.md), [RakutenAI](ja/reports/v4-20261016/external-rakuten-1p5b.md), [Sarashina](ja/reports/v4-20261016/external-sarashina-1p4b.md) |

## Historical V1 references

[FP32 results](ja/reference/results.md), [Core ML measurements](ja/reference/coreml-v1.md), [simulator memory](ja/reports/mac-20261006/simulator-memory.md), [real keyboard extension](ja/reports/mac-20261006/iphone-keyboard-memory.md), [artifact import](ja/reports/mac-20261006/handoff.md), and [merge verification](ja/reports/mac-20261006/merge-verification.md).

Methods: [corpus pipeline](ja/reference/data-pipeline.md), [AJIMEE export](ja/reference/ajimee-benchmark.md), [development generation](ja/reference/development-generation.md), [hybrid ranking](ja/reference/hybrid-ranking.md), [phrase demo](ja/reference/phrase-demo.md), and [Chinese prediction page](zh/reference/phrase-demo-zh.md).

`history/` preserves pre-measurement [deployment design](ja/history/deployment.md), [conversion commands](ja/history/coreml-guide.md), and [workflow status](ja/history/workflow.md). Historical expectations are distinct from subsequent measurements. Original JSON, candidate-level scores, and traces remain in Git-ignored `outputs/`.
