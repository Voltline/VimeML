# 20M Arch2 Loop Transformer 8-arm ablation (2026-11-30)

This study evaluates whether **Arch2** (`RoPE`, `GQA`, per-head `QK-RMSNorm`, `SwiGLU`, pre-`RMSNorm`, tied embeddings, `V=12,288`, context 128) and **Loop Transformer** weight sharing improve parameter efficiency, Chinese IME pinyin generation/prediction accuracy, or edge latency/memory trade-offs at the **20M** scale. Eight arms ran the same two-stage ablation schedule: Stage 1 base LM (`zh13-12k-fresh-s1-c128`, `budget_fraction = 0.5`, `422,365` updates, `lm_batch = 512`, LR `6e-4 -> 6e-5`, warmup `1,000`) followed by Stage 2 pinyin distillation (`zh-pinyin-v2-12k`, frozen 200M teacher `90e48fe4…`, `alpha = 0.5`, `T = 1.0`, `45,000` updates, LR `3e-4 -> 3e-5`, warmup `1,500`).

All metrics here are **development** results; `test` and `blind` splits were not opened. Because the `loop20m` arms used a `50%` Stage-1 budget and `45K`-step Stage-2 KD without Stage-3 colloquial fine-tuning, comparisons against released `vimeml-zh-v2-20m` (`colloq-c40`: `100%` Stage-1 + `90K` KD + `30K` colloquial) and historical `ref-kd-base`/`ref-kd-cont` (`100%` Stage-1 + `90K` KD) reflect both architecture and training-budget differences. `ime-pinyin-zh-colloq-v1` and `ime-typo-zh-v1` were skipped because this ablation was scoped before colloquial post-training. End-device Core ML and dual-iPhone results for the five selected representatives appear in [zh-loop20m-coreml.md](../mac-20261130/zh-loop20m-coreml.md). The Chinese version is at [docs/zh-CN/zh/reports/loop20m-ablation-20261130/record.md](../../../zh-CN/zh/reports/loop20m-ablation-20261130/record.md).

## Outcome & deployment status

- **Deployment status:** No checkpoint from this ablation replaces `vimeml-zh-v2-20m` (`colloq-c40`). Looped architectures (`a2`/`a4`/`a7`) are rejected for mobile deployment despite passing Core ML weight deduplication (~`24.3–24.9 MiB` compiled `.mlmodelc`), due to higher iPhone 13 Pro memory footprint (`91.1–93.0 MiB` resident after load, `107.3 MiB` peak vs `82.4–85.0 MiB` for unshared models) and `36%–61%` slower `score_b16` execution.
- **Retained for future mobile iterations:** Unshared **Arch2** baselines—specifically narrow-deep **`a1_deep_l18`** (`18L, d=320, H=5/KV=1, 19.98M`, matching `100%`-budget `ref-kd-base` at half the pretraining and KD steps, `125/125` Core ML `rescored` Top-1, `85.0–88.6 MiB` iPhone peak memory) and **`a0_arch2_l10`** (`10L, d=384, H=6/KV=2`, matching/beating `v2_c40` latency on iPhone)—along with the **`single_bos_nl`** multi-turn Predict formatting fix discovered in § Predict & E1 multi-turn forensics. One Core ML blocker to address before future release candidacy is higher cold-load latency on iPhone (`0.77–1.75 s` for `a0`/`a1` vs `0.41–0.47 s` for `v2_c40`).

## Arm matrix

| Arm | Structure (`prelude/core/coda`, `d_model`, `H/KV`, `d_ff`) | Extras (`norm` / `inject` / `LoRA` / `KV-share`) | `L_eff` / `KV` | Unique params |
|---|---|---|---:|---:|
| `a0_arch2_l10` | `10 / 0 / 0`, `d=384`, `6/2`, `992` | Unshared Arch2 baseline | `10 / 10` | `20,087,936` |
| `a1_deep_l18` | `18 / 0 / 0`, `d=320`, `5/1`, `672` | Iso-parameter deep-thin unshared control | `18 / 18` | `19,982,144` |
| `a2_cycle_strict` | `1 / 8 / 1`, `d=384`, `6/2`, `992`, `2x cycle` | `step_norm`, `tanh` anchor inject, `rank=0` | `18 / 18` | `20,098,176` |
| `a3_cycle_lora` | `1 / 8 / 1`, `d=384`, `6/2`, `928`, `2x cycle` | `step_norm`, inject, `lora_rank=16` | `18 / 18` | `20,192,384` |
| `a4_adj_lora` | `1 / 8 / 1`, `d=384`, `6/2`, `928`, `2x adjacent` | `step_norm`, inject, `lora_rank=16` | `18 / 18` | `20,192,384` |
| `a5_cycle_3x_lora` | `2 / 6 / 2`, `d=384`, `6/2`, `896`, `3x cycle` | `step_norm`, inject, `lora_rank=16` | `22 / 22` | `20,226,176` |
| `a6_isoflops_l6to10` | `1 / 4 / 1`, `d=384`, `6/2`, `960`, `2x cycle` | `step_norm`, inject, `lora_rank=16` (`-30%` params) | `10 / 10` | `14,146,176` |
| `a7_cycle_kvshare` | `1 / 8 / 1`, `d=384`, `6/2`, `928`, `2x cycle` | `a3` + `share_loop_kv` (loop 2 reuses loop 1 KV) | `18 / 10` | `20,060,800` |

## Conclusions

- **Arch2 + narrow depth (`a1_deep_l18`) beats shallow baseline without weight tying:** At 50% Stage-1 budget, `a1_deep_l18` achieves `+2.2 pt` (`p = 0.023`) over `a0_arch2_l10` on Stage-1 LM-mode pinyin generation (`53.6%` vs `51.4%`), and after 45K-step KD reaches `53.8%` self-rescored Top-1 (`+1.0 pt` vs `a0`, matching `100%`-budget `ref-kd-base`'s `53.9%`) and `93.61%` Standard rerank (`p = 0.029` vs `a0`). Across all metrics, no looped arm reliably outperforms `a1` (`±0.6 pt` generation Top-1, `p >= 0.39`). At 20M, gains from `L_eff = 18` come from effective depth per parameter rather than loop recurrence itself.
- **LoRA relaxation (`a3` vs `a2`) and adjacent scheduling (`a4` vs `a3`):** Rank-16 per-loop LoRA adds no consistent offline generation accuracy (`a3` `44.6%` / rescored `54.3%` vs `a2` `45.0%` / `53.2%`) and slows CPU eager execution on the PyTorch host (`229–253 ms` vs `198 ms` for `a1`). Adjacent execution (`[C1, C1, ...]`) improves single-step latency on Macs with larger L2 cache (`ext1` `1.50 ms` vs `a2` `2.53 ms`), but that advantage disappears on iPhone 13 Pro (`2.93 ms` vs `a7` `2.91 ms`) and leaves multi-candidate `score_b16` constrained by 18-layer compute.
- **Cross-loop KV sharing (`a7`) works in CUDA PyTorch but did not transfer to Core ML CPU:** In PyTorch (`CUDA graph fp16`), `a7` retains `a3`-level pinyin quality (`44.5%` / `53.7%`), reaches the highest KD Standard rerank (`93.68%`, `p = 0.038` vs `a0`), and matches `a1`'s graph latency (`72 ms` vs `73 ms`). However, under Core ML `CPU_ONLY` (`[zh-loop20m-coreml.md](../mac-20261130/zh-loop20m-coreml.md)`), `a7` did not lower Mac `loadorder` `phys_footprint` (`18.3–19.1 MiB` vs `15.3–16.2 MiB` for `a0`/`a1`) or iPhone 13 Pro peak memory (`107.3 MiB`).
- **30% parameter compression (`a6_isoflops_l6to10`):** At `14.15M` params (`L_eff = 10`), `a6` preserves `a0` latency (`50 ms` CUDA graph, `142 ms` CPU) at bounded quality cost (`4.421` vs `4.331` web BPC; `43.0%` vs `43.7%` gen Top-1, `p = 0.37`; `53.1%` vs `52.8%` rescored). Whether an unshared ~14M Arch2 matches or beats `a6` remains untested.
- **KD Predict regression was a multi-turn boundary OOD failure, not an architectural flaw:** The E1 investigation below traced the Stage-2 Predict drop (`a3`/`a5`/`a1`) to mid-sequence `EOS -> BOS` turn joins; switching multi-turn formatting to single-BOS newline (`single_bos_nl`) recovers all 7 tested 20M KD arms to `15.6%–16.2%` Track A Top-1 with zero retraining.

## Stage 1: base LM (milestone 20, FP32 validation & LM-mode pinyin)

| Arm | `web` BPC | `chat` BPC | `probe` BPC | Step time (ms) | Base `ime-pinyin-zh-v1` gen / rescored Top-1 | Paired vs `a0-base` (gen / `p`) |
|---|---:|---:|---:|---:|---:|---|
| `a0_arch2_l10` | 4.3310 | 5.6899 | 4.3169 | 19.6 | 51.4 / 51.3 | — |
| `a1_deep_l18` | 4.3236 | 5.6890 | 4.3090 | 28.1 | **53.6 / 53.6** | `+2.2` (`p = 0.023`) |
| `a2_cycle_strict` | 4.2810 | 5.6644 | 4.2663 | 28.5 | 53.1 / 53.0 | `+1.7` (`p = 0.076`) |
| `a3_cycle_lora` | 4.2814 | 5.6654 | 4.2661 | 36.7 | 51.7 / 51.6 | `+0.3` (`p = 0.74`) |
| `a4_adj_lora` | 4.2918 | 5.6819 | 4.2770 | 35.8 | 52.6 / 52.6 | `+1.2` (`p = 0.20`) |
| `a5_cycle_3x_lora` | **4.2678** | **5.6591** | **4.2536** | 44.5 | 52.4 / 52.3 | `+1.0` (`p = 0.28`) |
| `a6_isoflops_l6to10` | 4.4212 | 5.7480 | 4.4068 | 22.7 | 52.4 / 52.3 | `+1.0` (`p = 0.30`) |
| `a7_cycle_kvshare` | 4.2895 | 5.6732 | 4.2750 | 33.2 | 52.4 / 52.3 | `+1.0` (`p = 0.28`) |
| *hist. `tiny-zh13 d384-l9` m10* | 4.5477 | 5.8373 | 4.5336 | — | — | *(older architecture/data recipe, 50% milestone context)* |

At full 100% Stage-1 budget, the historical `ref-v1-lm` baseline scored `52.7%` / `52.6%` on `ime-pinyin-zh-v1` (LM mode), meaning `a1_deep_l18-base` already matched `ref-v1-lm` at half the base pretraining budget (different architecture and recipe).

## Stage 2: KD pinyin (`ime-pinyin-zh-v1` dev, `n = 3,444`, λ = 1.6)

Per-kind totals: `full = 578`, `mixed = 2,288`, `initials = 578`.

| Arm | Self-prior `all` T1/T3/T10 | `full / mixed / initials` T1 | **Self-rescored T1** (full/mixed/init) | `v1`-prior rescored T1 | Paired vs `a0` gen / rescored (`p`) |
|---|---|---|---:|---:|---|
| `a0_arch2_l10` | 43.7 / 59.7 / 68.9 | 80.1 / 40.3 / 20.6 | **52.8** (86.2 / 51.1 / 26.1) | 55.7 | — |
| `a1_deep_l18` | 44.9 / 59.9 / 69.9 | 80.3 / 41.8 / 21.8 | **53.8** (87.2 / 52.2 / 26.6) | 56.0 | `+1.2` (`0.098`) / `+1.0` (`0.25`) |
| `a2_cycle_strict` | 45.0 / 60.3 / 69.5 | 80.6 / 41.5 / 23.4 | **53.2** (86.3 / 51.4 / 26.8) | 55.7 | `+1.4` (`0.069`) / `+0.4` (`0.67`) |
| `a3_cycle_lora` | 44.6 / 59.5 / 70.0 | 80.3 / 41.3 / 21.8 | **54.3** (86.5 / 53.2 / 26.3) | 55.9 | `+0.9` (`0.24`) / `+1.5` (`0.047`) |
| `a4_adj_lora` | 45.2 / 60.0 / 70.3 | 79.9 / 42.2 / 22.5 | **55.0** (86.0 / 53.8 / 28.9) | **56.7** | `+1.6` (`0.030`) / `+2.2` (`0.009`) |
| `a5_cycle_3x_lora` | **45.5** / 59.7 / **70.3** | 80.8 / 42.6 / 21.6 | **54.7** (86.7 / 53.4 / 28.0) | 56.4 | `+1.8` (`0.014`) / `+1.9` (`0.031`) |
| `a6_isoflops_l6to10` | 43.0 / 58.3 / 68.8 | 78.4 / 39.8 / 20.4 | **53.1** (85.6 / 51.5 / 27.0) | 55.4 | `-0.7` (`0.37`) / `+0.3` (`0.72`) |
| `a7_cycle_kvshare` | 44.5 / 58.8 / 69.7 | 81.0 / 41.4 / 20.4 | **53.7** (86.3 / 52.2 / 26.8) | 56.1 | `+0.9` (`0.27`) / `+0.9` (`0.31`) |
| *`ref-kd-base` (100% + 90K)* | 44.4 / 59.2 / 69.0 | 78.7 / 41.6 / 21.1 | 53.9 (86.2 / 52.3 / 27.9) | 55.6 | `+0.7` (`0.41`) / `+1.1` (`0.20`) |
| *`ref-kd-cont` (100% + 90K)* | 44.2 / 60.6 / 70.0 | 79.6 / 41.5 / 19.7 | 54.8 (85.8 / 53.7 / 28.2) | 56.6 | `+0.6` (`0.46`) / `+2.0` (`0.014`) |

Under shared `v1`-prior rescoring, ordering matches `selfprior` with slightly tighter clustering (`a4` `56.7%`, `a5` `56.4%`, `a7` `56.1%`, `a1` `56.0%`, vs `a0` `55.7%`, none of the loop arms separated from `a1`). Final KD validation losses: `plain 4.22–4.36`, `full 0.25–0.28` (`tf_exact 0.68–0.70`), `mixed 0.81–0.87`.

## Standard IME rerank retention (`ime-standard-zh-v1` dev, `full` track, `n = 1,456`)

| Arm | Base Top-1 | KD Top-1 | KD vs `a0-kd` (McNemar `p`) |
|---|---:|---:|---:|
| `a0_arch2_l10` | 93.61% | 92.72% | — |
| `a1_deep_l18` | 93.68% | 93.61% | `0.029` |
| `a2_cycle_strict` | 94.02% | 93.27% | `0.31` |
| `a3_cycle_lora` | 93.96% | 93.34% | `0.19` |
| `a4_adj_lora` | 93.20% | 92.72% | `1.0` |
| `a5_cycle_3x_lora` | 94.30% | 92.93% | `0.76` |
| `a6_isoflops_l6to10` | 93.34% | 93.20% | `0.31` |
| `a7_cycle_kvshare` | **94.37%** | **93.68%** | `0.038` |

KD reduces Standard rerank by ~0.1–1.4 percentage points uniformly relative to each arm's Stage-1 base checkpoint; `a1` and `a7` match `colloq-c40`'s dev Standard Top-1 (`93.61%`).

## Predict & E1 multi-turn forensics (`ime-predict-zh-v1` dev)

On the full dev evaluation under standard multi-turn concatenation (`[BOS, turn, EOS, BOS, prefix]`), all 8 arms dropped after Stage-2 KD, with especially steep losses on `a3`, `a5`, and `a1`. An E1 diagnostic evaluated intermediate checkpoints (`0 / 15k / 30k / 45k`), probability mass decomposition (`512` stratified multi-turn contexts), and zero-retraining counterfactual decoding (`300/source` Track A `n = 1,200`, split `1,042` multi-turn + `158` single-turn; `150/source` Track C `n = 600`):

1. **KD trajectory (full dev, Track A `n = 7,200` / Track C `initials` `n = 2,400`):** Every arm drops cleanly in the first `15k` KD updates (Track A `-3.2 to -7.1 pt`, `C_init` `-8.9 to -18.3 pt`) with `0.0%` empty-prediction rate; healthy arms partially recover during cosine LR decay (`30k -> 45k`), while `a1`/`a3`/`a5` stay depressed (`a1`: `16.0 -> 9.8 -> 10.8 -> 10.8%`; `a3`: `16.2 -> 9.1 -> 10.9 -> 8.8%`; `a5`: `16.6 -> 11.0 -> 8.4 -> 8.5%`).
2. **Non-Han / EOS leakage falsified (`n = 512` + `han_renorm`):** In `raw` multi-turn contexts, `p_han` declines only modestly (`~0.92 -> 0.88–0.91`) and `p_eos` stays `0.007–0.015`, while full-candidate `mean_confidence` collapses by `-1.02 nats` (`a1`), `-1.63 nats` (`a3`), and `-1.89 nats` (`a5`). Masking all non-Han tokens (`han_renorm`) changes Track A Top-1 by only `-0.7 to +0.5 pt`, proving non-Han leakage is not the cause.
3. **Mid-sequence `EOS -> BOS` confirmed (`single_bos_nl` recovers all arms):** Replacing `[BOS, turn, EOS, BOS, prefix]` with `[BOS, turn1, "\n", turn2, "\n", prefix]` (`single_bos_nl`) — with zero weight changes — restores all 7 tested 20M KD arms to a narrow, healthy band:

| Model (`@45k`) | Full dev `baseline` (`n=7200/2400`) A1 / C_init | Subset `baseline` (`n=1200/600`) A1 / C_init | Subset **`single_bos_nl`** A1 / C_init | Subset `prefix_only` A1 / C_init | Subset `han_renorm` A1 / C_init |
|---|---:|---:|---:|---:|---:|
| `a0_arch2_l10` | 14.0 / 52.9 | 13.9 / 51.7 | **15.7** / 50.8 | 12.3 / 50.2 | 13.8 / 52.2 |
| `a1_deep_l18` | 10.8 / 46.0 | 10.6 / 46.5 | **15.7 / 54.5** | 12.1 / 51.5 | 10.6 / 46.5 |
| `a2_cycle_strict` | 14.0 / 55.0 | 13.3 / 52.7 | **16.2** / 51.5 | 13.4 / 50.7 | 13.2 / 52.8 |
| `a3_cycle_lora` | 8.8 / 37.5 | 8.6 / 35.3 | **16.2 / 53.8** | 11.5 / 50.2 | 8.5 / 35.8 |
| `a4_adj_lora` | 14.1 / 53.8 | 13.2 / 54.3 | **15.6 / 55.2** | 12.8 / 51.3 | 13.2 / 54.2 |
| `a5_cycle_3x_lora` | 8.5 / 35.2 | 8.0 / 37.2 | **16.1 / 54.2** | 11.9 / 49.2 | 8.1 / 37.2 |
| `a6_isoflops_l6to10` | 13.2 / 52.2 | — | — | — | — |
| `a7_cycle_kvshare` | 14.3 / 52.6 | 14.2 / 51.2 | **16.1 / 54.0** | 12.8 / 50.8 | 13.5 / 51.3 |
| `ref-kd-base` | — | 15.0 / 51.5 | 15.5 / 51.0 | 11.7 / 47.3 | 14.7 / 52.0 |
| `teacher_200m` | 20.2 / 64.1 | 20.1 / 62.0 | 18.3 / 60.5 | 16.1 / 57.7 | 19.8 / 62.3 |

On the degraded arms (`a5`/`a3`/`a1`), even dropping all dialogue history (`prefix_only`) improves multi-turn accuracy (`8.0 -> 11.9`, `8.6 -> 11.5`, `10.6 -> 12.1`), confirming that mid-sequence `EOS -> BOS` boundaries actively corrupt next-word logits after Stage-2 KD (whose samples use single-`BOS` task sequences). Future 20M iterations can either deploy `single_bos_nl` or mix `[BOS, turn, EOS, BOS, ...]` continuations into Stage-2 KD.

## Contention-free PyTorch latency (`p50` ms, `total / model / rescore`)

| Arm | CUDA graph FP16 | CUDA eager FP32 | CPU 8-thread FP32 |
|---|---:|---:|---:|
| `a0_arch2_l10` | **48** / 33 / 6 | **92** / 80 / 5 | 149 / 125 / 15 |
| `a1_deep_l18` | 73 / 55 / 10 | 144 / 128 / 8 | 198 / 173 / 18 |
| `a2_cycle_strict` | 76 / 57 / 10 | 160 / 144 / 9 | 254 / 219 / 24 |
| `a3_cycle_lora` | 83 / 64 / 11 | 179 / 157 / 10 | 229 / 201 / 22 |
| `a4_adj_lora` | 87 / 66 / 12 | 176 / 159 / 10 | 253 / 212 / 23 |
| `a5_cycle_3x_lora` | 108 / 83 / 15 | 221 / 201 / 12 | 268 / 233 / 25 |
| `a6_isoflops_l6to10` | 50 / 36 / 7 | 121 / 107 / 7 | **142** / 123 / 13 |
| `a7_cycle_kvshare` | 72 / 55 / 11 | 159 / 138 / 9 | 257 / 219 / 27 |
| *`ref-kd-base` (9L MHA)* | 25 / 17 / 2 | 56 / 44 / 2 | 119 / 101 / 10 |

## Caveats & skipped items

- Single seed per arm (`E3` multi-seed replication cancelled after iPhone memory/latency data eliminated looped candidates).
- Skipped benchmarks: `ime-pinyin-zh-colloq-v1` (models had no Stage-3 colloquial fine-tuning) and `ime-typo-zh-v1`; `single_bos_nl` Predict was verified on `1,200/600` stratified dev items rather than all `7,200` items + Track B keystroke simulation.
- Artifacts: `configs/zh/loop20m/base-*.toml`, `src/vimeml/training/model_loop_arch2.py`, `src/vimeml/deployment/loop_arch2_coreml.py`, `scripts/zh/deployment/coreml_loop20m.py`, `tests/test_loop_arch2.py`, `tests/test_deployment_loop20m.py`.
