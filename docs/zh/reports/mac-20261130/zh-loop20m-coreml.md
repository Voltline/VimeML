# `loop20m` Representative 20M Arch2 / Loop Transformer Core ML & Dual-iPhone Evaluation — 2026-11-30

This report follows [mac-zh-loop20m.md](../../mac/mac-zh-loop20m.md) and records the Core ML conversion (`stateless` + `kvbatch-v4` `fp32kv` hybrid INT8), Mac Python alignment, 125-case search/rescoring checks, Mac latency/`loadorder` memory profiling, and same-build dual-iPhone (`iPhone 16 Pro Max`, `iPhone 13 Pro`) measurements across five representative architectures selected from the [loop20m ablation](../loop20m-ablation-20261130/record.md), alongside deployed `vimeml-zh-v2-20m` (`colloq-c40`, 9L d384 MHA). No `loop20m` model was shipped into production; the run serves as architectural and runtime guidance for future mobile iterations.

The Chinese version is at [docs/zh-CN/zh/reports/mac-20261130/zh-loop20m-coreml.md](../../../zh-CN/zh/reports/mac-20261130/zh-loop20m-coreml.md).

**Environment & Toolchain**

- **Mac host:** Apple Silicon Mac (`macOS 27.3` `arm64`), CPython `3.11.17`, PyTorch `2.7.1`, `coremltools 9.0`, NumPy `2.3.5`, `sentencepiece 0.2.1`.
- **Core ML target:** `mlprogram`, iOS 18 target, `CPU_ONLY`, `fp32kv` variant (`atol = 3e-4, rtol = 3e-4, per_sum = 1e-3`).
- **Quantization (`loop_parameter_selection`):** `linear_symmetric` per-block `block_size = 32` (`int8-b32`) on all base/embedding matrices divisible by 32; `per_channel` INT8 fallback on rank-16 `LoRAAdapter` matrices (`a4`: 96 constants; `a7`: 80 constants; `a0`/`a1`/`a2`: 0 per-channel constants).
- **Physical devices:** `iPhone 16 Pro Max` (`iPhone17,2`) and `iPhone 13 Pro` (`iPhone14,2`), Release `-O` WMO build, `CPU_ONLY`.
- **125-case development input:** `outputs/vime-fixtures/zh-generation-v1-lm-r2/cases.jsonl` (`development` only; `test` and `blind` were not touched). All item-level text and candidates are omitted; only counts and item IDs appear below.

---

## 1. Key Takeaways on the Five Engineering Questions

1. **Does Core ML deduplicate tied loop weights? Yes, completely.**
   - Compiled `.mlmodelc` bundles and `weight.bin` files for looped arms match unshared 20M arms: `a2_cycle_strict` `24.36 MiB` (`25,542,583 B`, weights `21.68 MiB`), `a4_adj_lora` `24.88 MiB` (`26,093,302 B`, weights `21.89 MiB`), and `a7_cycle_kvshare` `24.33 MiB` (`25,516,170 B`, weights `21.66 MiB`), compared with `a0_arch2_l10` `23.19 MiB` (`24,321,430 B`, weights `21.64 MiB`) and `a1_deep_l18` `24.34 MiB` (`25,517,396 B`, weights `21.55 MiB`). Only `~1.1–1.7 MiB` of MIL graph metadata is added for 18 effective layers.
2. **Do rank-16 LoRA adapters + hybrid INT8 pass all alignment gates? Yes, `5/5`.**
   - `stateless-align-fp32`: `5/5` passed (`max_abs = 2.00e-5` to `2.38e-5`).
   - `kv-fp32kv/int8-merged-align` vs stateless INT8: `5/5` passed (`0` rows outside tolerance; `a4_adj_lora` `1.81e-5` and `a7_cycle_kvshare` `2.48e-5` were tighter than `a1` `4.01e-5` and `a2` `4.02e-5`).
   - Core ML `fixture` parity (`8/8` cases): `5/5` achieved `8/8` `same_order` (`step_max <= 2.10e-5`, `score_max <= 2.36e-5`).
   - *(Deviation logged on FP32 preparation check: `eager_fp16kv` was relaxed from hard-fail to diagnostic logging because 18-layer `a1_deep_l18` and `a7_cycle_kvshare` exceeded `zh-v1`'s `1e-2` 9-layer continuation-sum bound (`0.0306` and `0.0139`); only `fp32kv` is built/deployed, where all 5 arms passed `eager_fp32kv` & `traced_fp32kv` within `1.72e-5–4.15e-5`.)*
3. **What is the Apple Silicon CPU latency ranking across Mac and dual iPhones?**
   - Consistent ordering on Mac, `iPhone 16 Pro Max`, and `iPhone 13 Pro`: **`a0_arch2_l10` ≈ `v2_c40` > `a1_deep_l18` >> `a4_adj_lora` > `a7_cycle_kvshare` ≈ `a2_cycle_strict`**.
   - `a0_arch2_l10` (`10L, KV=10×2`) matches or slightly leads `v2_c40` on `prompt_prefix`, `extend_prefix_1`, and `scored_step_b16` (`17%` faster on 16 PM `step16`), and trails by only `4%–10%` on `score_b16`.
   - `a1_deep_l18` (`18L, d=320, KV=18×1`) incurs low per-layer dispatch overhead (`score_b16` `16.71–17.89 ms` on 16 PM, `25.46–26.20 ms` on 13 Pro — `12%–13%` slower than `a0`).
   - `a4_adj_lora`'s adjacent locality helps on single-token `extend_prefix_1` on Mac (`1.50 ms` vs `a2` `2.53 ms`) and `p50_search` (`89.8 ms` vs `a1` `92.1 ms`), but vanishes on `iPhone 13 Pro`'s smaller L2 cache (`2.93 ms` vs `a7` `2.91 ms`). Across all 3 looped arms (`d=384, L_eff=18`), compute-bound `score_b16` is `35%–44%` slower than `a1` and `52%–61%` slower than `a0` (`34.58–36.92 ms` on 13 Pro).
4. **Do all 5 arms pass the 125-case dev generation & self-rescoring parity check?**
   - Four arms pass `>= 122/125` `rescored` Top-1 (`a1` `125/125`, `a7` `125/125`, `a4` `123/125`, `a2` `123/125`), while **`a0_arch2_l10` is `121/125`** (one case below the `122/125` heuristic target; `gen` Top-1 is `123/125`). All `rescored` flips are near-tie quantization perturbations (`max_common_final_diff = 0.4640–0.6820`).
5. **Does cross-loop KV reuse (`a7`, `KV=10`) reduce Core ML memory footprint?**
   - **No on Core ML `CPU_ONLY`.** `a7_cycle_kvshare` had the highest Mac `loadorder` peak `phys_footprint` (`18.3–19.1 MiB` vs `15.3–16.0 MiB` for `a0` and `15.3–16.2 MiB` for `a1`), and on `iPhone 13 Pro` both `a4` and `a7` reached `91.1–93.0 MiB` post-load resident (`107.3 MiB` peak vs `82.4 MiB` for `v2_c40` and `85.0 MiB` for `a0`/`a1`).

---

## 2. Mac Package Sizes, Numerical Alignment, & 125-Case Search Check

| Arm | KV `(L, KV_H, D)` | `.mlmodelc` (`MiB` / bytes) | `weight.bin` (`MiB`) | `stateless-fp32` `max_abs` | `kv-int8` `max_abs` | `fixture` (`step` / `score`, `order`) | `125` `prompt` / `gen` / **`rescored`** | Max `|Δfinal|` | Mac `p50` search / rescore |
|---|---|---|---:|---:|---:|---|---|---:|---:|
| `a0_arch2_l10` | `(10, 2, 64)` | `23.19` (`24,321,430`) | `21.64` | `2.38e-5` | `2.50e-5` | `2.10e-5` / `1.21e-5` (`8/8`) | `125` / `123` / `121` | `0.6820` | `66.1` / `8.0` ms |
| `a1_deep_l18` | `(18, 1, 64)` | `24.34` (`25,517,396`) | `21.55` | `2.00e-5` | `4.01e-5` | `1.43e-5` / `2.36e-5` (`8/8`) | `125` / `124` / **`125`** | `0.5259` | `92.1` / `9.8` ms |
| `a2_cycle_strict` | `(18, 2, 64)` | `24.36` (`25,542,583`) | `21.68` | `2.10e-5` | `4.02e-5` | `1.53e-5` / `1.40e-5` (`8/8`) | `125` / `121` / `123` | `0.4702` | `100.8` / `12.8` ms |
| `a4_adj_lora` | `(18, 2, 64)` | `24.88` (`26,093,302`) | `21.89` | `2.29e-5` | **`1.81e-5`** | `2.00e-5` / `1.93e-5` (`8/8`) | `125` / `124` / `123` | **`0.4640`** | `89.8` / `12.0` ms |
| `a7_cycle_kvshare` | `(10, 2, 64)` | `24.33` (`25,516,170`) | `21.66` | `2.34e-5` | `2.48e-5` | `1.48e-5` / `2.27e-5` (`8/8`) | `125` / **`125`** / **`125`** | `0.5077` | `99.3` / `13.3` ms |

`rescored` Top-1 mismatch IDs (`int8-merged` vs each arm's PyTorch FP32 reference, development set only):
- `a0_arch2_l10` (4): `zh-pin-cped-2f7811e078/mixed`, `zh-pin-risawoz-e24c0caece/mixed`, `zh-pin-crosswoz-997c8b4056/initials`, `zh-pin-crosswoz-c9e4907485/initials` (`gen` mismatch IDs: `zh-pin-cped-2f7811e078/initials`, `zh-pin-crosswoz-6d6c574d75/initials`).
- `a1_deep_l18` (0): none (`gen` mismatch ID: `zh-pin-kdconv-edc6c7bb2b/initials`).
- `a2_cycle_strict` (2): `zh-pin-crosswoz-440bf7eb30/mixed`, `zh-pin-cped-cbbdd438e3/initials`.
- `a4_adj_lora` (2): `zh-pin-kdconv-399293663e/mixed`, `zh-pin-risawoz-85008309ed/initials`.
- `a7_cycle_kvshare` (0): none (`0` mismatches in both `gen` and `rescored`).

---

## 3. Mac Latency & `loadorder` Memory

### 3.1 Mac CPU latency (`p50 / p95` ms, `prefix_via = prefix`)

| Arm | `p48 prefix` | `p48 ext1` | `p48 step16` | `p48 score16` | `p80 prefix` | `p80 ext1` | `p80 step16` | `p80 score16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_c40` | 4.05 / 4.51 | 1.52 / 1.90 | 3.90 / 4.54 | **17.66 / 18.31** | 5.08 / 5.81 | **1.47** / 1.70 | **3.89 / 4.31** | **17.96 / 18.82** |
| `a0_arch2_l10` | 4.04 / 4.71 | 1.53 / 1.75 | **3.70 / 4.21** | 18.35 / 19.23 | **4.54 / 5.17** | 1.62 / 2.03 | 4.10 / 4.49 | 18.68 / 19.43 |
| `a1_deep_l18` | **3.98 / 4.17** | 1.64 / 1.93 | 4.56 / 4.82 | 20.95 / 21.65 | 6.66 / 7.21 | 1.48 / **1.51** | 4.53 / 5.86 | 21.61 / 22.34 |
| `a4_adj_lora` | 6.25 / 6.77 | **1.50 / 1.66** | 4.19 / 4.89 | 28.57 / 29.68 | 8.74 / 9.05 | 1.53 / 1.64 | 5.09 / 5.67 | 29.22 / 30.20 |
| `a7_cycle_kvshare` | 6.93 / 7.71 | 2.21 / 2.60 | 5.43 / 5.78 | 28.36 / 29.53 | 9.17 / 9.67 | 2.48 / 2.75 | 5.98 / 6.62 | 29.27 / 30.19 |
| `a2_cycle_strict` | 7.28 / 7.90 | 2.53 / 2.81 | 5.83 / 6.54 | 28.77 / 29.83 | 10.10 / 10.76 | 2.62 / 3.06 | 5.83 / 6.23 | 29.30 / 30.44 |

### 3.2 Mac `loadorder` delta `phys_footprint` medians (`MiB`: `load_peak / after_rounds / peak`)

| Arm | `score>prefix>scored` | `prefix>score` | `score>scored` | `scored>score` |
|---|---|---|---|---|
| `v2_c40` | 1.5 / 3.8 / 17.4 | 1.3 / 2.4 / 15.9 | 1.3 / 3.4 / 16.9 | 1.2 / 3.3 / 16.8 |
| `a0_arch2_l10` | 1.5 / 2.5 / **16.0** | 1.3 / 1.8 / **15.3** | 1.5 / 2.5 / **16.0** | 1.3 / 2.3 / **15.8** |
| `a1_deep_l18` | 1.9 / 2.9 / 16.2 | 1.4 / 2.0 / **15.3** | 1.5 / 2.8 / **16.0** | 1.5 / 2.6 / **15.8** |
| `a2_cycle_strict` | 2.3 / 3.5 / 17.1 | 1.7 / 2.6 / 16.2 | 2.2 / 3.1 / 16.7 | 2.1 / 3.0 / 16.6 |
| `a4_adj_lora` | 2.1 / 3.8 / 17.4 | 1.8 / 2.8 / 16.4 | 1.8 / 3.6 / 17.2 | 1.9 / 3.3 / 16.8 |
| `a7_cycle_kvshare` | 2.2 / 3.5 / 19.1 | 1.7 / 2.7 / 18.3 | 1.7 / 3.0 / 18.6 | 1.7 / 3.0 / 18.6 |

---

## 4. Physical iPhone Screening & Same-Build Measurements (`-O` WMO, `CPU_ONLY`)

Based on Mac metrics, **4 candidate arms** (`a0_arch2_l10`, `a1_deep_l18`, `a4_adj_lora`, `a7_cycle_kvshare`) plus deployed **`v2_c40`** advanced to real-device testing. `a2_cycle_strict` was screened out on Mac because `a4_adj_lora` outperformed it on Mac latency and dev accuracy while `a7_cycle_kvshare` covered the cycle topology with smaller KV.

### 4.1 `iPhone 16 Pro Max` (`iPhone17,2`)

| Arm | Cold load `score/prefix/scored` (ms) | `p48 prefix` | `p48 ext1` | `p48 step16` | `p48 score16` | `p80 prefix` | `p80 ext1` | `p80 step16` | `p80 score16` | Resident / Peak `phys` (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_c40` | **401 / 290 / 321** | 3.39 / 3.57 | 1.50 / 1.70 | 3.68 / 4.14 | **13.98** / 17.46 | **4.14 / 4.21** | 1.30 / 1.38 | 3.36 / 3.44 | **14.45 / 14.78** | 61.8 / **82.7** |
| `a0_arch2_l10` | 820 / 629 / 798 | **3.21 / 3.27** | **1.21 / 1.26** | **3.04 / 3.09** | 14.88 / **15.22** | 4.20 / 4.25 | **1.23 / 1.33** | **3.14 / 3.21** | 15.87 / 16.20 | 53.8 / 84.7 |
| `a1_deep_l18` | 1415 / 1150 / 1396 | 3.80 / 3.85 | 1.47 / 1.53 | 3.55 / 3.63 | 16.71 / 17.08 | 5.10 / 5.15 | 1.50 / 1.56 | 3.66 / 3.75 | 17.89 / 18.12 | 59.3 / 88.6 |
| `a4_adj_lora` | 1620 / 1416 / 1718 | 5.19 / 5.26 | 1.53 / 1.56 | 3.99 / 4.13 | 24.02 / 24.36 | 7.52 / 7.57 | 1.54 / 1.57 | 4.18 / 4.26 | 25.15 / 25.56 | 70.9 / 88.6 |
| `a7_cycle_kvshare` | 1472 / 1217 / 1497 | 5.80 / 5.88 | 2.15 / 2.23 | 4.79 / 4.92 | 25.02 / 25.33 | 7.98 / 8.10 | 2.13 / 2.19 | 4.82 / 4.90 | 25.92 / 26.20 | **52.0** / 88.6 |

### 4.2 `iPhone 13 Pro` (`iPhone14,2`)

| Arm | Cold load `score/prefix/scored` (ms) | `p48 prefix` | `p48 ext1` | `p48 step16` | `p48 score16` | `p80 prefix` | `p80 ext1` | `p80 step16` | `p80 score16` | Resident / Peak `phys` (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_c40` | **467 / 405 / 439** | 5.18 / 5.31 | 1.83 / 1.89 | **5.06** / 5.55 | **21.70 / 22.29** | 6.89 / 7.08 | 1.81 / 1.87 | **5.11 / 5.18** | **22.24 / 22.72** | 61.6 / **82.4** |
| `a0_arch2_l10` | 919 / 773 / 937 | **5.06 / 5.13** | **1.67 / 1.71** | 5.07 / **5.24** | 22.68 / 23.19 | **6.65 / 6.81** | **1.70 / 1.75** | 5.15 / 6.86 | 23.20 / 23.37 | **54.0** / 85.0 |
| `a1_deep_l18` | 1635 / 1439 / 1747 | 6.10 / 6.16 | 2.03 / 2.15 | 5.70 / 5.83 | 25.46 / 25.60 | 8.04 / 8.10 | 1.96 / 2.09 | 5.95 / 6.14 | 26.20 / 26.40 | 62.4 / 85.0 |
| `a4_adj_lora` | 1871 / 1602 / 2011 | 8.41 / 9.45 | 2.93 / 3.12 | 7.29 / 7.36 | 34.58 / 34.94 | 11.41 / 11.46 | 2.92 / 3.06 | 7.50 / 7.74 | 35.43 / 35.79 | 91.1 / **107.3** |
| `a7_cycle_kvshare` | 1727 / 1442 / 1789 | 9.01 / 9.23 | 2.91 / 3.05 | 7.61 / 7.70 | 35.75 / 36.16 | 12.07 / 12.17 | 2.97 / 3.15 | 7.82 / 7.91 | 36.50 / 36.92 | 93.0 / **107.3** |

---

## 5. Architectural & Deployment Verdict for Future Iterations

- **Looped variants (`a2`, `a4`, `a7`) are excluded from future mobile candidates:** Although Core ML deduplicates weights cleanly (`~24–25 MiB`), 18 effective `d=384` layers slow `score_b16` by `36%–61%`, raise per-function cold load to `1.44–2.01 s` (`iPhone 13 Pro`), and increase `iPhone 13 Pro` peak memory to `107.3 MiB`.
- **`a1_deep_l18` (`18L d=320 H=5/KV=1`) is the primary structural candidate** for future full-budget (`100%` Stage-1 + `90K` KD + colloquial) mobile training: `125/125` Core ML `rescored` Top-1, `24.34 MiB` `.mlmodelc`, `85.0–88.6 MiB` iPhone peak memory (matching `v2_c40`), and `16.7–26.2 ms` `score_b16` latency.
- **`a0_arch2_l10` (`10L d=384 H=6/KV=2`)** offers the lowest latency and fastest cold load among Arch2 variants (`p48 step16` faster than `v2_c40`), if future tests resolve or accept the `121/125` boundary quantization sensitivity.
- **Cold-load regression to investigate before shipping Arch2 on Core ML:** Even unshared `a0_arch2_l10` (`0.77–0.94 s`) and `a1_deep_l18` (`1.44–1.75 s`) take roughly `2×–3.7×` longer to load per function on iPhone than `v2_c40` (`0.41–0.47 s`), likely from RoPE / grouped-GQA graph initialization or greater layer count in the Core ML CPU backend.
- **Integration contracts documented in `VimeLMManifestZhLoop20M-<arm>-fp32kv.json`:** dynamic KV shapes `(kv_cache_layers, B, n_kv_heads, len, 64)` and `predict_context_mode: "single_bos_nl"`.
