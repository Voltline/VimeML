# `loop20m` 代表性 20M 模型 Core ML 导出与实机对比指南（Mac & Vime）

本任务书规范在 Mac（Core ML 导出 / 编译 / 对齐 / 延迟与内存测量）与 Vime（iPhone 真机对比）之间完成 5 个代表性 `20M Arch2` / `Loop Transformer` 模型的验证与筛优，并与现网同体量基线 `vimeml-zh-v2-20m`（`colloq-c40`，9 层 d384 MHA）对比。完整执行结果已归档于 [zh-loop20m-coreml.md](../reports/mac-20261130/zh-loop20m-coreml.md)。英文原版见 [docs/zh/mac/mac-zh-loop20m.md](../../../zh/mac/mac-zh-loop20m.md)。

---

## 1. 代表性模型矩阵（Mac 自动测 5 个 → iPhone 仅挑 3–4 个实测）

所有 5 个模型均已完成 Stage 1 预训练（`50%` 预算）与 Stage 2 200M 教师拼音蒸馏（`45K` 步，`V = 12,288, context = 128`），本次**不重训、不改权重**：

| 代号 | 结构 | 总参数 | `L_eff` | KV Cache 形状 `(L_kv, B, KV_H, len, D)` | 选型代表目的 |
|---|---|---:|---:|---|---|
| `a0_arch2_l10` | 10 层无循环 Arch2 (`d=384, H=6/KV=2`) | 20.09M | 10 | `(10, B, 2, len, 64)` | Arch2（RoPE + GQA + QK-Norm）基准，对比现网 `v2-20m` |
| `a1_deep_l18` | 18 层窄深无循环 (`d=320, H=5/KV=1`) | 19.98M | 18 | `(18, B, 1, len, 64)` | 无共享主候选：检验 Apple Silicon CPU 上 18 个薄层的调度开销与单 KV 头收益 |
| `a2_cycle_strict` | 循环 2 遍严格共享 (`1+8×2+1, d=384, LoRA=0`) | 20.10M | 18 | `(18, B, 2, len, 64)` | 纯权重共享对照：实测 Core ML `.mlmodelc` 是否对共享权重去重 |
| `a4_adj_lora` | 相邻重复循环 + rank-16 LoRA (`1+8×2+1, adjacent`) | 20.19M | 18 | `(18, B, 2, len, 64)` | 研发集拼音首选率最高（自重排 55.0%）；检验手机 L1/L2 缓存局部性及 rank-16 LoRA 量化与算子开销 |
| `a7_cycle_kvshare` | 循环 2 遍 + 跨轮 KV 共享 + LoRA (`share_loop_kv`) | 20.06M | 18 | `(10, B, 2, len, 64)` | 验证 `kv_cache_layers=10` 跨轮 KV 复用在 Core ML 下的带宽与 `phys_footprint` 节省 |

**实机筛选原则**：Mac 上用统一脚本跑完上述 5 个；移交 Vime 跑 iPhone 真机时，只挑 **3–4 个**（必测 `a0_arch2_l10`、`a1_deep_l18`，再从 `{a2_cycle_strict, a4_adj_lora, a7_cycle_kvshare}` 中按 Mac 体积/对齐/速度保留 1–2 个，与现网 `v2-20m c40` 同包对照）。

---

## 2. 本次重点验证的 5 个问题

1. **Core ML 权重是否去重**：`a2_cycle_strict` 与 `a4_adj_lora` 编译后 `.mlmodelc` 是否保持 ~`24 MiB` 量级，还是被展开复制？
2. **LoRA 与 INT8 对齐**：`loop_parameter_selection` 对整除 32 矩阵做 `int8-b32`、`rank=16` LoRA 做 `per_channel` INT8，在 `a4`/`a7` 上是否全部通过无状态与 `kvbatch-v4` 对齐门禁？
3. **Apple Silicon CPU 端延迟排序**：18 薄层（`a1`）、adjacent 权重局部性（`a4`）与循环组在 Mac 及 iPhone 上的实际延迟如何？
4. **125 题搜索与自重排门禁**：在 `fp32kv` + INT8 下，`rescored` Top-1 相对各臂 PyTorch FP32 参考能否达到 `>= 122/125`？
5. **跨轮 KV 共享（`a7`）内存载荷**：`a7`（`KV=10`）相比 `a4` 与 `a1` 在 `loadorder` 与真机上的 `phys_footprint` 表现。

---

## 3. Mac 操作步骤

```bash
python3 -m unittest tests.test_deployment_loop20m -v
python3 -X utf8 scripts/zh/deployment/coreml_loop20m.py run-all \
  --arm all \
  --variant fp32kv \
  --output-dir outputs/deployment/loop20m-mac \
  --v2-package <path/to/c40/int8-merged>
```

分阶段调试（`check`、`build`、`measure`、`loadorder`、`search`、`fixture`、`ios`）须输出至全新目录，不覆盖已有产物。

---

## 4. Vime 真机集成注意事项

1. **KV 张量形状由清单驱动**：不同于 `v2-20m` 写死的 `(9, B, 6, len, 64)`，需从各 `Resources/VimeLMManifestZhLoop20M-<arm>-fp32kv.json` 读取 `kv_cache_layers`、`n_kv_heads`、`head_dim`。
2. **Predict 多轮历史拼接方式（`single_bos_nl`）**：按清单声明的 `predict_context_mode: "single_bos_nl"` 将多轮历史拼为 `[BOS, turn1, "\n", turn2, "\n", prefix]`，避免 KD 后序列中部 `EOS -> BOS` 触发失稳。
3. **同构建测量项**（口径同 [zh-v2-20m.md](../reports/mac-20261121/zh-v2-20m.md)）：三函数冷加载耗时、常驻与峰值 `phys_footprint`、`prompt_prefix` / `extend_prefix_1` / `scored_step_b16` / `score_b16` 的 p50/p95 及 125 题 fixture 一致性。

---

## 5. 交付规范

- 不在 Mac 上执行 `git commit` 或 `git push`。
- 在 `docs/zh/reports/mac-<YYYYMMDD>/zh-loop20m-coreml.md` 整理汇总数据，不含外部基础设施路径、凭据或基准原文。
