# vimeml-ja-v6 desktop latency, PyTorch on Windows

> [Chinese version](../../../zh-CN/ja/reports/ja-v6-desktop-latency-20261128/report.md) (reference text)

2026-11-28. Release gate 4 of the [v6 release scope](../../release-ja-v6-plan.md): desktop latency of `vimeml-ja-v6-200m` in PyTorch on Windows, measured as for the [Chinese v2 desktop models](../../../zh/reports/zh-desktop-latency-20261118/report.md). `vimeml-ja-v6-20m` (c40) was measured alongside. No Mac INT8 test is made for the desktop model.

**Result**: with CUDA graphs in FP16, the 200M shows the reranked AzooKey list in 19 / 31 ms (p50 / p95) and the full flow with generation in 115 / 280 ms. FP16 and FP32 give the same displayed top 1 on all 600 items. The 200M is meant for a GPU: on the CPU the full flow takes 2.0 / 4.2 s.

## Setup

- **Machine**: Windows laptop, RTX 5060 Laptop GPU, Intel CPU with 8 torch threads; Python 3.13.5, PyTorch 2.10.0+cu128. TF32 off.
- **Models**: the 200M FP32 desktop bundle (`artifacts/releases/vimeml-ja-v6-200m/inference`, logits equal to checkpoint `47721ddd…` exactly) and the c40 checkpoint (`19b04ddf…`).
- **Inputs**: all 600 items of `ime-kana-ja-v1` development (full reading, left context as in the item); every 6th item (100) on the CPU. Five warm-up items are not counted.
- **Script**: [latency_ja.py](../../../../scripts/ja/benchmarks/latency_ja.py) (commit `ecdccd8`). Per item, with the device synchronized:
  - **rerank**: AzooKey N-best 20 scored with `gen_score` and `lm_score` and ordered by `gen + 1.6 × lm`. This is the list the client shows on every key.
  - **full flow**: constrained beam 16 search (top 10), then the union with the AzooKey 20 scored and ordered the same way. This is the list the client merges after a pause. The union averages 20.2 candidates: most generated texts are already in AzooKey's list.
- **Backends**: eager FP32; CUDA graph decode (`zh_torch_graph.GraphBackend`, batch 16, cache widths 32/64/128) in FP32 and FP16. FP16 casts the weights, which scoring uses too. Graph capture takes 1.1–2.1 s once at load and is not counted.
- All runs were repeated with the machine otherwise idle; the figures below are from that run. A first run overlapped with other work on the same machine and gave higher p95 in places, with identical accuracy.

## Results (ms, p50 / p95)

| Model | Backend | Rerank | Full flow | Full flow parts (p50): search model / search Python / scoring |
| --- | --- | --- | --- | --- |
| 200M | **graph FP16** | **19 / 31** | **115 / 280** | 82 / 10 / 22 |
| 200M | graph FP32 | 42 / 96 | 254 / 589 | 176 / 12 / 62 |
| 200M | eager FP32 | 45 / 100 | 298 / 643 | 217 / 11 / 65 |
| 200M | CPU, 8 threads, FP32 | 453 / 1,262 | 2,048 / 4,243 | 1,210 / 30 / 770 |
| c40 | **graph FP16** | **13 / 16** | **50 / 94** | 27 / 8 / 14 |
| c40 | graph FP32 | 12 / 17 | 55 / 121 | 33 / 8 / 14 |
| c40 | eager FP32 | 11 / 16 | 149 / 310 | 129 / 8 / 13 |
| c40 | CPU, 8 threads, FP32 | 61 / 166 | 363 / 731 | 251 / 9 / 102 |

Full flow by answer length, graph FP16:

| Model | 4–10 chars (176) | 11–20 chars (215) | 21–40 chars (209) |
| --- | --- | --- | --- |
| 200M | 70 / 98 | 110 / 174 | 199 / 330 |
| c40 | 35 / 45 | 48 / 63 | 74 / 110 |

- **Rerank on every key**: the 200M with graph FP16 is within 60 ms on 600 / 600 items (max 50 ms); in FP32 on 462 / 600. c40 is within 60 ms on every item on every GPU backend.
- **Full flow**: the search's decode steps dominate and grow with the reading length. For the 200M each step reads all weights, so FP16 halves it (graph FP32 254 → FP16 115 ms); graphs alone save little (eager 298 → graph 254). For the 20M, graphs are the main gain (eager 149 → graph 55) and FP16 adds little.
- For reference, the Chinese v2-200m on the same machine (graph FP16, search plus rescoring) takes 83 / 205 ms. The Japanese full flow scores its union of about 20 candidates twice, with `gen_score` and `lm_score`; scoring is 22 ms of its p50.

## Accuracy across backends

| Model | Backend | Rerank lenient / exact Top-1 | Full flow lenient / exact Top-1 | Search fallbacks |
| --- | --- | --- | --- | --- |
| 200M | graph FP16, graph FP32, eager FP32 | 530 / 424 | 536 / 433 | 0 |
| c40 | graph FP16, graph FP32, eager FP32 | 525 / 432 | 529 / 440 | 0 |

- FP16 against FP32 (graph and eager): the displayed top 1 of both lists is identical on 600 / 600 items, for both models.
- Against the judged development results: c40 529 / 440 equals the judged 3.3 rows exactly. The 200M's lenient 536 equals the judged 2.2 result; exact is 433 against 432. Its displayed top 1 matches the confirmation preflight rows (FP32, on the training GPU) on 599 / 600 items. The one difference (`wrime-0104`) appears identically in eager FP32 here, so it comes from the GPU, not from FP16 or graphs.

## Release

- Gate 4 is met: `vimeml-ja-v6-200m` has its Windows PyTorch desktop latency. The desktop configuration is CUDA graphs in FP16.
- Released the same day in `200m/` of `Voltline/vimeml-ja-v6` (FP32 bundle and evaluation summary, revision `fb554807`).
