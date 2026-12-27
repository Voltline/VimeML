# Chinese 20M inference study

**Exploration complete. Integration deferred.** On M3, keeping the original generator and changing only rescoring reduced median latency by 13.6% and incremental peak footprint by 3.81 MiB in the matched round. The shared KV arena was faster but added 3.33 MiB at peak and 6.70 MiB at the end. Test tree rescoring first under the keyboard extension's memory budget.

Training and release defaults stay unchanged. See the [follow-up proposal](plan.md) and [Chinese report](../../../zh-CN/zh/reports/zh-coreml-inference-study/report.md).

## Core ML setup

Code reference `71555b9`, [inc-kl-r2](../zh-inc-kl-r2-confirmation-20261222/report.md), inference weights SHA-256 `2807f3203dcdbf3866653b0f1df87d8afb8d35bd5d227be15e431c9ff650b1cc`. Apple M3, 8 cores, 16 GiB, macOS 27.3.1, coremltools 9.0, PyTorch 2.7.1. Target iOS 18, CPU_ONLY, symmetric INT8 block-32 weights, FP32 compute and KV. Both experimental packages contain identical 22,628,992-byte weight files.

| Arm | Generation | Rescoring |
| --- | --- | --- |
| base | v4 scored with parent-indexed private KV | score per candidate row |
| hybrid | Original scored | tree per unique history |
| shared | step appends KV and masks by ancestry | Same tree |

All three use prefix for the plain LM context. The tree keys each node by parent and current token, assigns positions by depth and exposes the prefix, ancestors and self. Each node projects all 12,288 logits. Each target uses its indexed logit minus that node's log-sum-exp. The step graph returns only new KV. The host still makes active history contiguous and the graph concatenates old and new KV.

### Paired timing

Eight constructed initial strings × three contexts. Each request generates seven characters and EOS with beam 16 and a first-letter character constraint from the Vime dictionary. Timing covers the prompt, buffer handling, beam selection, tree construction, generation and plain LM scoring. Encoding and allowed lists are prepared beforehand. Multi-syllable words, CONT, consensus windows, Rime and final fusion need device tests.

Five functions loaded in one process. One warm-up per arm, then one run per arm per input. Each of six execution orders occurred four times. Background priority, math library threads limited to one, CPU idle above 48% before dispatch. Other workloads were active. Wall-clock totals measured directly, linear percentile interpolation.

| Arm | Generate p50 ms | Rescore p50 ms | Total p50 ms | Total p95 ms | Faster than base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 137.07 | 60.08 | 198.02 | 252.05 | — |
| hybrid | 144.06 | 28.23 | 171.15 | 232.87 | 20/24 |
| shared | 115.46 | 26.20 | 144.91 | 213.19 | 23/24 |

112 positions became 14–44 nodes, median 34.5. Median paired savings were 25.42 ms for hybrid and 49.34 ms for shared. Both matched the final 16 candidates, order and separate LM ranking in 24/24 cases. Maximum absolute cumulative generation differences were zero and below 1.91e-5 respectively. Rescoring errors were below 1.15e-5 per position and 2.29e-5 per sum.

In [paired.csv](data/paired.csv), dividing case by eight gives the context index and the remainder identifies the initials. Order starts at zero. cpu_ms measures process CPU time. match and the three errors compare with base. Scheduling outliers affect p95 in this small sample.

### Memory by process

Use `proc_pid_rusage` V4 phys_footprint. Subtract current usage after Python imports and input preparation, before function loads. Lifetime peak covers load, warm-up and 24 requests. End usage is measured immediately after the loop. Each process below reopened compiled assets and loaded only its three functions.

| Process | Incremental peak MiB | Incremental end MiB |
| --- | ---: | ---: |
| base_b | 26.69 | 20.31 |
| shared_b | 30.02 | 27.02 |
| base_c | 24.80 | 18.42 |
| hybrid_c | 20.98 | 17.98 |

Hybrid reduced peak by 15.4%. The 0.44 MiB end difference is smaller than the 1.89 MiB spread between baseline runs. Long-term retention remains open. First observed load peaks rose by 55.03 MiB for base_a and 54.00 MiB for hybrid_b. The latter stopped after 18 timed cases due to host load and contributes only a load observation. There is one complete reopened-process memory run per experimental arm.

In [memory.csv](data/memory.csv), sampled_request_peak_mib is the absolute request peak polled at roughly 1.5 ms intervals when instrumented. load_ms sums three function constructors. Measure the keyboard budget again in a common Swift host given the roughly 284 MiB Python baseline.

## Supporting experiments

- Windows rs-p05 FP32 on 64 seven-letter validation prompts reduced total p95 from 87.66 to 64.84 ms and live tensor peak p95 from 7.49 to 4.52 MiB. M3 inc-kl-r2 PyTorch FP32 reduced incremental process peak from 24.50 to 18.86 MiB. The shared path reversed direction on Core ML INT8. Profile contiguous copies, concatenation and specialization.
- With all 256 synthetic positions unique on Windows, the tree with 64-node tiles took 71.06 ms median versus 61.65 ms dense. Retain a fallback for low reuse. This Core ML tree projects all unique nodes at once.
- See [width experiments and next steps](plan.md). Compare arms within each study because inputs, weights or runtimes vary across studies.
