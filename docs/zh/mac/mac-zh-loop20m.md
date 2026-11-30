# `loop20m` Representative 20M Models Core ML & Vime Comparison Brief (Mac & iPhone)

This brief specifies Core ML (`stateless` + `kvbatch-v4` `fp32kv` hybrid INT8) conversion, alignment, Apple Silicon latency/memory profiling, 125-case development parity checking, and dual-iPhone screening for five representative `20M Arch2` / `Loop Transformer` models against deployed `vimeml-zh-v2-20m` (`colloq-c40`, 9L d384 MHA). Results from this run are archived in [zh-loop20m-coreml.md](../reports/mac-20261130/zh-loop20m-coreml.md). The Chinese mirror is at [docs/zh-CN/zh/mac/mac-zh-loop20m.md](../../zh-CN/zh/mac/mac-zh-loop20m.md).

---

## 1. Representative Matrix (5 on Mac -> 3–4 Selected for iPhone)

All five models completed Stage 1 pretraining (`50%` budget) and Stage 2 pinyin distillation (`45K` steps from the 200M teacher, `V = 12,288, context = 128`). Weights are frozen for conversion:

| Arm | Structure | Unique params | `L_eff` | KV cache `(L_kv, B, KV_H, len, D)` | Evaluation target |
|---|---|---:|---:|---|---|
| `a0_arch2_l10` | Unshared 10L Arch2 (`d=384, H=6/KV=2`) | 20.09M | 10 | `(10, B, 2, len, 64)` | Arch2 (`RoPE + GQA + QK-Norm`) baseline vs `v2-20m (c40)` |
| `a1_deep_l18` | Narrow-deep unshared 18L (`d=320, H=5/KV=1`) | 19.98M | 18 | `(18, B, 1, len, 64)` | Unshared deep-thin candidate; 18-layer CPU dispatch & 1 KV head |
| `a2_cycle_strict` | Strictly tied 2× cycle loop (`1+8×2+1, d=384, LoRA=0`) | 20.10M | 18 | `(18, B, 2, len, 64)` | Pure weight-tying control; Core ML weight deduplication check |
| `a4_adj_lora` | Adjacent loop + rank-16 LoRA (`1+8×2+1, adjacent`) | 20.19M | 18 | `(18, B, 2, len, 64)` | Top dev pinyin accuracy (`55.0%` rescored); cache locality & LoRA INT8 cost |
| `a7_cycle_kvshare` | Cycle 2× + cross-loop KV sharing + rank-16 LoRA | 20.06M | 18 | `(10, B, 2, len, 64)` | Bandwidth and `phys_footprint` savings of `kv_cache_layers = 10` |

**Screening rule:** Run all 5 automatically on Mac; advance only 3–4 candidates (`a0`, `a1`, plus the best 1–2 loop arms on Mac) to physical iPhone testing alongside `v2-20m (c40)`.

---

## 2. Five Open Engineering Questions Covered

1. **Core ML weight deduplication:** Does `.mlmodelc` on `a2_cycle_strict` / `a4_adj_lora` deduplicate tied loop layers (`~21–25 MiB`) or unroll copies (`~35 MiB`)?
2. **LoRA rank-16 hybrid INT8 alignment:** Does `loop_parameter_selection` (`int8-b32` where divisible by 32, `per_channel` INT8 on rank-16 LoRA) pass all `stateless` and `kvbatch-v4` tolerances on `a4`/`a7`?
3. **Apple Silicon CPU latency (`a1` vs `a0` vs looped arms):** How do 18 thin unshared layers (`a1`), adjacent weight reuse (`a4`), and rank-16 LoRA behave across Mac, `iPhone 16 Pro Max`, and `iPhone 13 Pro`?
4. **125-case development search & rescoring gate:** Under `fp32kv` + INT8, do all arms stay `>= 122/125` `rescored` Top-1 relative to each arm's PyTorch FP32 reference?
5. **Cross-loop KV reuse (`a7`) memory impact:** Does `kv_cache_layers = 10` lower `loadorder` and on-device `phys_footprint` relative to `a4` and `a1`?

---

## 3. Mac Execution Commands

```bash
python3 -m unittest tests.test_deployment_loop20m -v
python3 -X utf8 scripts/zh/deployment/coreml_loop20m.py run-all \
  --arm all \
  --variant fp32kv \
  --output-dir outputs/deployment/loop20m-mac \
  --v2-package <path/to/c40/int8-merged>
```

Per-stage debugging (`check`, `build`, `measure`, `loadorder`, `search`, `fixture`, `ios`) must target a fresh `--output-dir` without overwriting existing artifacts.

---

## 4. Vime On-Device Integration Requirements

1. **Manifest-driven dynamic KV shape:** Unlike `v2-20m`'s fixed `(9, B, 6, len, 64)`, read `kv_cache_layers`, `n_kv_heads`, and `head_dim` from each model's `Resources/VimeLMManifestZhLoop20M-<arm>-fp32kv.json`.
2. **Predict multi-turn context format (`single_bos_nl`):** Format multi-turn histories as `[BOS, turn1, "\n", turn2, "\n", prefix]` per `predict_context_mode: "single_bos_nl"` to avoid mid-sequence `EOS -> BOS` OOD instability after Stage-2 KD.
3. **Metrics (same `-O` build as [zh-v2-20m.md](../reports/mac-20261121/zh-v2-20m.md)):** Cold load latency (`score` / `prefix` / `scored`), resident/peak `phys_footprint`, `prompt_prefix` / `extend_prefix_1` / `scored_step_b16` / `score_b16` p50/p95 latencies, and 125-case fixture parity.

---

## 5. Mac Deliverables Policy

- Do not run `git commit` or `git push`.
- Archive findings under `docs/zh/reports/mac-<YYYYMMDD>/zh-loop20m-coreml.md` with no external infrastructure paths, credentials, or benchmark item text.
