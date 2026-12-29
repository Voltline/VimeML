# `vimeml-zh-v3-20m` Architecture Evolution and Wave 1–6 Record

Compiled 2026-12-29. Chinese source: [docs/zh-CN/zh/training/training-zh-v3-20m-plan.md](../../../zh-CN/zh/training/training-zh-v3-20m-plan.md).

## Goals and Constraints

- Keep the `zh13` 12,288-piece tokenizer (SHA256 `68bd37c4…7e5a`), `context_length = 128`, tied embedding/output head, and the existing Chinese training corpora while redesigning the mobile 20M backbone (`tiny_gpt_zh_v3`) for `INT8 block-32` Core ML CPU execution, lower memory footprint, and lower per-keystroke latency.
- Select architectures strictly on `development` splits, avoid 4-bit quantization (earlier `INT4 b32` and 4-bit palettization showed elevated argmax flips), and preserve `CONT_ID = 37` with single-branch syllable-consensus sliding decoding.

## Wave 1–6 Convergence

- **Waves 1–2 (50% Stage 1 + 45K KD)**: Evaluated fused QKV/FFN, `RoPE` + per-head `QK-norm`, cross-layer KV sharing, `ShortConv`, `qkv_conv`, and training-only multi-token prediction (`MTP`, stripped at export for zero inference overhead). Eliminated `d_emb = 192`, `dual_exit`, and `logit_softcap = 30.0`.
- **Wave 3 (16L / 12L hybrids, full budget, 2 seeds + device eval)**: `fast12_hyb_s2` (4 ShortConv + 8 MQA) reduced memory (`38.35 MiB`, `−36.1%`) but ran `+2.6 ms` slower than `v2` at `p50` (`73.6` vs `71.0 ms`).
- **Wave 5 (operator attribution & pruning)**: Matched comparisons isolated `ShortConv` rolling buffers as the main device latency cost, while `RoPE + QK-norm` added only `+0.32 ms` at `p50` and gained `+3` items on the 240-item device set. Gated rescoring (`s7_b12_g4`) skipped `~12%–13.5%` of rescores and cut `4.0–6.5 ms`.
- **Wave 6 (pure fused MQA + RoPE + QK-norm, 15.7M–18.7M)**: Locked `0` `ShortConv`, no `qkv_conv`, fused QKV/FFN, `RoPE + QK-norm`, and `n_kv_heads = 1, head_dim = 64`.

## Selected Candidate: `w6_m9_d384_s2`

| Field | Value |
| --- | --- |
| Architecture | `tiny_gpt_zh_v3` (`vimeml-zh-v3-20m`) |
| Depth / width / heads | 9 layers, `d_model = d_emb = 384`, `Q = 6 / KV = 1` (6:1 MQA), `head_dim = 64`, SwiGLU `d_ff = 960` |
| Position & norm | `RoPE` (`theta = 10000`) + per-head `QK-norm` + Pre-RMSNorm (`eps = 1e-5`), bias-free, 0 `ShortConv`, no `qkv_conv` |
| Deployed params / KV layers | `17,776,896` / `9` (KV cache `1/6` of `v2`'s 9L × 6 KV heads) |
| Tokenizer & context | SentencePiece unigram `12,288` (`68bd37c4…7e5a`), `context = 128`, `CTX=4, READ=5, OUT=6, CONT=37` |
| Training chain (`s2`) | Stage 1 (`844,730` steps, `zh13-12k-fresh-s2-c128`) → `200M` KD (`90,000`) → `colloq-c40` (`30,000`) → `rs-p05` (`10,000`) → `inc-kl` (`4,000`, `seed = 20261222`) |
| Checkpoint SHA256 | `52b44967d918e736a5ec9f5fbcce4b7de55d5c1c5f9bcc5af95f20636ea71e30` |

## Wave 6 Development Summary (`development` only)

Full decode (`beam = 16, topk = 10, λ = 1.6`) and online sliding (`4,552` `ime-pinyin-zh-colloq-v1` dev inputs, paired against `inc-kl-r2`):

| Model | Colloq λ1.6 (`λ0`) | Public λ1.6 (`f/m/i`) | New-word `B / A / o` | Standard | Online `cons_s7` Top-1 (`Flip ≥1c`) | Online `s7_b12_g4` Top-1 (`Flip ≥1c`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inc-kl-r2` (current `v2`) | `42.53` (`38.36`) | `56.50` (`86.5/55.6/29.9`) | `31.38 / 4.48 / 28.72` | `93.68` | `40.38` (`24.24%`) | — |
| `w6_m10_d320_s1-inc` | `42.86` (`38.55`) | `55.81` (`86.8/54.6/29.6`) | `30.46 / 4.25 / 29.53` | `93.68` | `40.75` (`24.25%`) | `40.00` (`25.35%`) |
| `w6_m8_d384_s1-inc` | `42.64` (`37.65`) | `55.02` (`87.5/53.5/28.4`) | `28.28 / 4.71 / 28.72` | `92.72` | `40.69` (`24.36%`) | `39.52` (`25.30%`) |
| `w6_m9_d384_s1-inc` | `41.98` (`38.09`) | `56.74` (`87.0/55.7/30.4`) | `28.39 / 4.02 / 29.19` | `94.37` | `40.36` (`23.82%`) | `39.63` (`25.00%`) |
| **`w6_m9_d384_s2-inc`** | **`42.51` (`38.86`)** | **`56.21` (`86.3/54.9/31.1`)** | **`29.43 / 3.45 / 29.77`** | **`93.75`** | **`40.55` (`24.17%`)** | **`39.72` (`25.05%`)** |

Single-BOS prediction (`single_bos_nl`) for `w6_m9_d384_s2-inc`: `A1 = 14.92%`, `C_init = 55.0%`. Configs are under `configs/zh/v3_w6/`, model code in `src/vimeml/training/model_zh_v3.py`, and deployment/Core ML conversion in `src/vimeml/deployment/zh_v3_coreml.py` and `scripts/zh/deployment/coreml_zh_v3.py`.
