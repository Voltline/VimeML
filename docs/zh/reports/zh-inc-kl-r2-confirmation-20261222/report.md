# Confirmation of `inc-kl-r2` (incremental stability and consensus sliding, 2026-12-22)

Run once under the [preregistered confirmation plan](../../benchmarks/confirmation-zh-inc-kl-r2-plan.md) (plan and runner committed at `55cebc0`) on the three `r2` test splits (second opening, baseline `rs-p05`) and `ime-standard-zh-v1-r1` `blind`: **passed**. `inc-kl-r2` (`r2-kl-w15-lr12`, step 4,000, SHA256 `9d743340…ba54`) with single-branch consensus sliding decoding (default `cons_s7_cb06`, `cont_id = 37`) is cleared to replace `rs-p05` (`31f52f2b…8cbc`) as `vimeml-zh-v2-20m`. Mac Core ML and iPhone 13 Pro results are in [mac-zh-v2-20m-inc-kl-r2.md](../../mac/mac-zh-v2-20m-inc-kl-r2.md). This report publishes aggregate numbers and cluster IDs only, never test or blind text or candidates. The Chinese version, [docs/zh-CN/zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md](../../../zh-CN/zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md), is the reference text.

## Locked artifacts and preflight

- `consumption.json`: single finished attempt `run-01` (`opened_at`: `2026-12-22T05:49:55+0000`, `status`: `finished`, `passed`: `true`).
- `summary.json` SHA256: `8b8cd2da403ea7db895bf9b51b25c3adfefd0eda6125d1db9203f73ad8353e50`.
- `descriptive.json` SHA256: `a90094c48b8ccbb52c8e8b2f140205036cb8961b653b9249ff47f5f0d9ee7286`.
- `preflight.json` SHA256: `3b5c210af36fe43bd2177e44a6f8a3594a9708da4525b507adc007f38b6e8be0`.
- FP32 inference bundle `artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference/manifest.json` SHA256: `e820574a5a290687d476cb38532aa3bd0b20e957f47772f23e0b205fc19eb287` (`weights.pt`: `2807f320…1cc`, `config.json`: `471db91e…97c5`, `tokenizer.model`: `68bd37c4…7e5a`).
- Reused SHA256-locked baseline full-decode rows (`rs-p05` and `colloq-c40` on `r2` test and dev) come from `outputs/benchmarks/zh-newword-reuse-confirmation/run-01/`.

Preflight (`passed: true`, test/blind unopened):

- `golden_incremental`: `cont_id = 37`, `72/72` trajectories with `0` step mismatches, `10/10` backspace rollbacks with `0` failures.
- `ime-pinyin-zh-newword-v1` development: `2,590` inputs, `0` flips, `top1_moved = 0.0`.
- `ime-pinyin-zh-colloq-v1-r1` development: `4,509` inputs, `0` flips, `top1_moved = 0.0`.

## Decision

Full decoding uses `mode = task, beam = 16, topk = 10, λ = 1.6, prior = self`. Primary online decoding is `cons_s7` (`max_active_syls = 7, min_lookahead_syls = 3, commit_margin = 0.8, allow_forced_commit = false, warm_beam = true, hysteresis_eta = 0.6`): `rs-p05` uses `end_mode = eos`, `inc-kl-r2` uses `end_mode = cont_or_eos, cont_id = 37, cont_bias = -0.6`. Paired tests are two-sided sentence-cluster sign-flip tests (20,000 permutations, α = 0.05); Standard blind uses exact two-sided McNemar (α = 0.05).

| Condition | Clusters / sample | Baseline | `inc-kl-r2` | Diff (net / `+/−`) | `p` | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- |
| **H1**: `colloq-r2` test online `cons_s7` `Flip ≥1c` | `797` / `4,710` inputs / `70,843` transitions | `19,113` (`26.98%`) | **`17,938` (`25.32%`)** | **`-1,175` (`-1.66` pt, 400 improved / 224 worsened)** | `5.00e-05` | pass |
| Guard 1: `colloq-r2` test online `cons_s7` final Top-1 vs `rs-p05` | `797` / `4,710` | `1,846` (`39.19%`) | `1,881` (`39.94%`) | `+35` (`+0.74` pt, `+110/−75`) | `0.0504` | pass |
| Guard 2: `colloq-r2` test full-decode self-rescored Top-1 vs `rs-p05` | `797` / `4,710` | `42.36%` | `42.42%` | `+0.06` pt (`+75/−72`) | `0.892` | pass |
| Guard 3: `public-r2` test full-decode self-rescored Top-1 vs `rs-p05` | `564` / `3,372` | `54.36%` | `54.30%` | `-0.06` pt (`+49/−51`) | `0.934` | pass |
| Guard 4a: `newword` test `B` full-decode Top-1 vs `rs-p05` | `156` / `934` | `31.16%` | `30.73%` | `-0.43` pt (`+14/−18`) | `0.652` | pass |
| Guard 4b: `newword` test `B` full-decode Top-1 vs `colloq-c40` | `156` / `934` | `24.73%` | `30.73%` | `+6.00` pt (`+67/−11`) | `5.00e-05` | pass |
| Guard 5: `newword` test `o` full-decode Top-1 vs `rs-p05` | `157` / `934` | `26.12%` | `26.12%` | `0.00` pt (`+13/−13`) | `1.00` | pass |
| Guard 6a: `Standard blind` full vs `vimeml-tiny-zh-v1` | `1,445` / 0 fallbacks | `1,355` (`93.77%`) | `1,367` (`94.60%`) | `+12` (`+24/−12`) | `0.0652` | pass |
| Guard 6b: `Standard blind` full vs `rs-p05` | `1,445` / 0 fallbacks | `1,363` (`94.33%`) | `1,367` (`94.60%`) | `+4` (`+5/−1`) | `0.219` | pass |

**H1 `colloq-r2` test online `cons_s7` net improved and worsened cluster IDs**:

- Fewer flips (`400` clusters): `zh-colloq-douban-03575b17db`, `zh-colloq-douban-06d24dd5ff`, `zh-colloq-douban-06e50ef089`, `zh-colloq-douban-0fd890459e`, `zh-colloq-douban-105411be3f`, `zh-colloq-douban-123cbf32c4`, `zh-colloq-douban-1c5f4a9b55`, `zh-colloq-douban-1e05d72491`, `zh-colloq-douban-200e9ba2e7`, `zh-colloq-douban-23a095bf2d`, `zh-colloq-douban-249877c6bd`, `zh-colloq-douban-24de2a6dc0`, `zh-colloq-douban-27f4edc282`, `zh-colloq-douban-280573e294`, `zh-colloq-douban-2bd33f7f2a`, `zh-colloq-douban-2cb4a6955d`, `zh-colloq-douban-2dac6444e0`, `zh-colloq-douban-2fbca998f7`, `zh-colloq-douban-30716a0e28`, `zh-colloq-douban-3181248c00`, `zh-colloq-douban-33de7b4583`, `zh-colloq-douban-35bca7b089`, `zh-colloq-douban-35ea39e077`, `zh-colloq-douban-3677c233d3`, `zh-colloq-douban-3851c7cc74`, `zh-colloq-douban-38a18eaa7f`, `zh-colloq-douban-3a37226ef0`, `zh-colloq-douban-3bb0e33146`, `zh-colloq-douban-3c49a8bd13`, `zh-colloq-douban-3c7c63a64c`, `zh-colloq-douban-3c89e7d053`, `zh-colloq-douban-3e5aac996d`, `zh-colloq-douban-42f85cab43`, `zh-colloq-douban-455aed80d8`, `zh-colloq-douban-4663a56c53`, `zh-colloq-douban-472cf06ab1`, `zh-colloq-douban-4bce3b496d`, `zh-colloq-douban-4c392d4c6f`, `zh-colloq-douban-4d037bd704`, `zh-colloq-douban-4d15bdc05c`, `zh-colloq-douban-4e72ec8e0e`, `zh-colloq-douban-4e79dff42a`, `zh-colloq-douban-54b9a814d6`, `zh-colloq-douban-5c2bb3bf18`, `zh-colloq-douban-5c9411469d`, `zh-colloq-douban-623d17aaac`, `zh-colloq-douban-6241164a41`, `zh-colloq-douban-637916eacb`, `zh-colloq-douban-6633675f59`, `zh-colloq-douban-6689f76828`, `zh-colloq-douban-6e341be69b`, `zh-colloq-douban-6f2bdc81a2`, `zh-colloq-douban-7158e9e3ca`, `zh-colloq-douban-72e9e18399`, `zh-colloq-douban-735e31e766`, `zh-colloq-douban-76043b8994`, `zh-colloq-douban-7d259189cc`, `zh-colloq-douban-7d35bf2f57`, `zh-colloq-douban-7d5decc3a2`, `zh-colloq-douban-7e0e432bb5`, `zh-colloq-douban-7fc0953907`, `zh-colloq-douban-81fa77d064`, `zh-colloq-douban-8301ed2c2a`, `zh-colloq-douban-8325db1c0d`, `zh-colloq-douban-8457f77bb8`, `zh-colloq-douban-860e268998`, `zh-colloq-douban-8643cad2d1`, `zh-colloq-douban-8764b09f79`, `zh-colloq-douban-87d9fede89`, `zh-colloq-douban-89a98f09c3`, `zh-colloq-douban-8c1b8725bc`, `zh-colloq-douban-8d4d1e945f`, `zh-colloq-douban-8f43162b6a`, `zh-colloq-douban-93dfdebe81`, `zh-colloq-douban-942bda0f51`, `zh-colloq-douban-959a05578e`, `zh-colloq-douban-9884c04a17`, `zh-colloq-douban-99f6fe183b`, `zh-colloq-douban-9d29e8a71a`, `zh-colloq-douban-a050f2fe36`, `zh-colloq-douban-a05b31fd4e`, `zh-colloq-douban-a063dc00d4`, `zh-colloq-douban-a0ef52d22a`, `zh-colloq-douban-a627c5188c`, `zh-colloq-douban-aa1611eaeb`, `zh-colloq-douban-aaf3c9026b`, `zh-colloq-douban-ac897cebbd`, `zh-colloq-douban-acbc4ff678`, `zh-colloq-douban-ae605fc557`, `zh-colloq-douban-b711b5f593`, `zh-colloq-douban-bb6bdcb211`, `zh-colloq-douban-c512fb3a3c`, `zh-colloq-douban-c5742b5bed`, `zh-colloq-douban-c5f306109e`, `zh-colloq-douban-c69b0e2c23`, `zh-colloq-douban-c825dc376a`, `zh-colloq-douban-ccb1a3ea40`, `zh-colloq-douban-cd82a833b1`, `zh-colloq-douban-cefcc3caa6`, `zh-colloq-douban-cfef17eb1c`, `zh-colloq-douban-d0b77b4d83`, `zh-colloq-douban-d15d8b1053`, `zh-colloq-douban-d3a5ce289e`, `zh-colloq-douban-d443f95d98`, `zh-colloq-douban-d46f084dd5`, `zh-colloq-douban-d52fc19052`, `zh-colloq-douban-d9092a51e5`, `zh-colloq-douban-e23a419415`, `zh-colloq-douban-e82cd4896e`, `zh-colloq-douban-e88584576d`, `zh-colloq-douban-ec271fc690`, `zh-colloq-douban-f01b4beb21`, `zh-colloq-douban-f75a4ea6a6`, `zh-colloq-douban-f8ab93dac1`, `zh-colloq-douban-fa191b4c0b`, `zh-colloq-douban-fc180e1d38`, `zh-colloq-lccc-0364ce1eb1`, `zh-colloq-lccc-09b147a159`, `zh-colloq-lccc-1255ca8bb5`, `zh-colloq-lccc-15c2822fcb`, `zh-colloq-lccc-1868dc22a3`, `zh-colloq-lccc-1ef2f9854e`, `zh-colloq-lccc-241ea70779`, `zh-colloq-lccc-26d5ac09bd`, `zh-colloq-lccc-292a92e86f`, `zh-colloq-lccc-2c25962551`, `zh-colloq-lccc-2c8e9e308a`, `zh-colloq-lccc-2cbc97b4d9`, `zh-colloq-lccc-2ddc16ac5f`, `zh-colloq-lccc-300f665ac2`, `zh-colloq-lccc-3178c80530`, `zh-colloq-lccc-357377fb1f`, `zh-colloq-lccc-3586f692e6`, `zh-colloq-lccc-362dcf91e2`, `zh-colloq-lccc-377ee94898`, `zh-colloq-lccc-38c68e26e9`, `zh-colloq-lccc-3beb7ed205`, `zh-colloq-lccc-3c8f323f07`, `zh-colloq-lccc-3e6086161e`, `zh-colloq-lccc-4153130e1c`, `zh-colloq-lccc-416395c4d1`, `zh-colloq-lccc-41773f1fbc`, `zh-colloq-lccc-41ad86d20e`, `zh-colloq-lccc-438d75d98b`, `zh-colloq-lccc-44ad48ca76`, `zh-colloq-lccc-47a8fc4138`, `zh-colloq-lccc-47da9c60ef`, `zh-colloq-lccc-49e1dd64bb`, `zh-colloq-lccc-5076dd14bd`, `zh-colloq-lccc-5216adb0f0`, `zh-colloq-lccc-52bfd8e41a`, `zh-colloq-lccc-5344926f50`, `zh-colloq-lccc-539296f845`, `zh-colloq-lccc-5720e346e5`, `zh-colloq-lccc-574479e573`, `zh-colloq-lccc-5ad943159f`, `zh-colloq-lccc-61c3f2b247`, `zh-colloq-lccc-62581a9ea4`, `zh-colloq-lccc-65a4fcdf8c`, `zh-colloq-lccc-65baad1572`, `zh-colloq-lccc-668c9c71e9`, `zh-colloq-lccc-6a1c502f57`, `zh-colloq-lccc-6b903ab663`, `zh-colloq-lccc-6c480211af`, `zh-colloq-lccc-6ffcf73691`, `zh-colloq-lccc-711d95ba2b`, `zh-colloq-lccc-7140491a5e`, `zh-colloq-lccc-731c526e9a`, `zh-colloq-lccc-746249c748`, `zh-colloq-lccc-757772df3f`, `zh-colloq-lccc-7703f0b059`, `zh-colloq-lccc-7aef97d9e5`, `zh-colloq-lccc-7be0bd7ca7`, `zh-colloq-lccc-8140404a5c`, `zh-colloq-lccc-8339c4ddba`, `zh-colloq-lccc-8a040de4fa`, `zh-colloq-lccc-8a3964f4d7`, `zh-colloq-lccc-8b728f7ace`, `zh-colloq-lccc-8c596d8965`, `zh-colloq-lccc-8e5e736fe1`, `zh-colloq-lccc-8e6d9f1c82`, `zh-colloq-lccc-936b1b430c`, `zh-colloq-lccc-96deca3d84`, `zh-colloq-lccc-97c140d9dd`, `zh-colloq-lccc-9b1f157f81`, `zh-colloq-lccc-9d7fda86d6`, `zh-colloq-lccc-9dfbd53d86`, `zh-colloq-lccc-a22db7b82f`, `zh-colloq-lccc-a297acaed3`, `zh-colloq-lccc-a45d61335f`, `zh-colloq-lccc-a5f564263a`, `zh-colloq-lccc-a7eeba3741`, `zh-colloq-lccc-a8abe5623d`, `zh-colloq-lccc-a8b7850427`, `zh-colloq-lccc-a93ace91d5`, `zh-colloq-lccc-ab422868c6`, `zh-colloq-lccc-ad0d8c70d7`, `zh-colloq-lccc-ad5c749f48`, `zh-colloq-lccc-b374b6acc3`, `zh-colloq-lccc-b4ab08d6fb`, `zh-colloq-lccc-b8cdbd0dac`, `zh-colloq-lccc-bb178cddab`, `zh-colloq-lccc-bccbb8ccc3`, `zh-colloq-lccc-bed48a6946`, `zh-colloq-lccc-bf479ace72`, `zh-colloq-lccc-bf6c22e3ec`, `zh-colloq-lccc-c4f6353200`, `zh-colloq-lccc-c551d1f758`, `zh-colloq-lccc-c624f14900`, `zh-colloq-lccc-c9ae711dc0`, `zh-colloq-lccc-cf849ad7a3`, `zh-colloq-lccc-d318e36b0f`, `zh-colloq-lccc-d8c5f7e721`, `zh-colloq-lccc-d934b7c83f`, `zh-colloq-lccc-d9cbefdc2b`, `zh-colloq-lccc-dd8aec2135`, `zh-colloq-lccc-e3b74f1165`, `zh-colloq-lccc-e63cc16060`, `zh-colloq-lccc-e6aab4c5eb`, `zh-colloq-lccc-e7c48943d3`, `zh-colloq-lccc-ea08a201c6`, `zh-colloq-lccc-ea1181da14`, `zh-colloq-lccc-ea27cc5016`, `zh-colloq-lccc-ea5523d7c6`, `zh-colloq-lccc-eb40453bfb`, `zh-colloq-lccc-eea9cc5bd1`, `zh-colloq-lccc-f01066364d`, `zh-colloq-lccc-f1298cb4d5`, `zh-colloq-lccc-f4e4236383`, `zh-colloq-lccc-f5cda037c5`, `zh-colloq-lccc-f6167e0e4d`, `zh-colloq-lccc-f6226c67af`, `zh-colloq-lccc-fc363503fb`, `zh-colloq-lccc-fe9571bff2`, `zh-colloq-mmchat-01fec78a2f`, `zh-colloq-mmchat-04cc45422c`, `zh-colloq-mmchat-069c5b4de5`, `zh-colloq-mmchat-099c07682b`, `zh-colloq-mmchat-0a4cbbbf58`, `zh-colloq-mmchat-0d4d8626bb`, `zh-colloq-mmchat-15c56a3db4`, `zh-colloq-mmchat-184ab82cd1`, `zh-colloq-mmchat-237a6b7820`, `zh-colloq-mmchat-2690059842`, `zh-colloq-mmchat-2a62d45dc4`, `zh-colloq-mmchat-2a917da75d`, `zh-colloq-mmchat-345532b9ac`, `zh-colloq-mmchat-3b2afecb6e`, `zh-colloq-mmchat-3c00937f0d`, `zh-colloq-mmchat-441f8c56f3`, `zh-colloq-mmchat-46dac16fbe`, `zh-colloq-mmchat-4b6b5d759e`, `zh-colloq-mmchat-4b837318b8`, `zh-colloq-mmchat-4ca9715e4f`, `zh-colloq-mmchat-5ee21f9086`, `zh-colloq-mmchat-5fe0582dff`, `zh-colloq-mmchat-60fc4dcac2`, `zh-colloq-mmchat-63af9228b4`, `zh-colloq-mmchat-66552c9b32`, `zh-colloq-mmchat-6addff2ed0`, `zh-colloq-mmchat-6c7dd0d76d`, `zh-colloq-mmchat-704c531022`, `zh-colloq-mmchat-7207db0643`, `zh-colloq-mmchat-7bfd992df8`, `zh-colloq-mmchat-7e0308d164`, `zh-colloq-mmchat-7e0ef1fc69`, `zh-colloq-mmchat-8234487a18`, `zh-colloq-mmchat-8597f35688`, `zh-colloq-mmchat-85b3f79da1`, `zh-colloq-mmchat-8b5e50377e`, `zh-colloq-mmchat-8cf325911d`, `zh-colloq-mmchat-8e9ac89af6`, `zh-colloq-mmchat-8f2098348b`, `zh-colloq-mmchat-976663229b`, `zh-colloq-mmchat-9d5ac89c76`, `zh-colloq-mmchat-a230fd0d84`, `zh-colloq-mmchat-a28eaa382d`, `zh-colloq-mmchat-a384944c21`, `zh-colloq-mmchat-a437c59d9a`, `zh-colloq-mmchat-a4a1d63bd9`, `zh-colloq-mmchat-a551358fa8`, `zh-colloq-mmchat-ae0be30665`, `zh-colloq-mmchat-b10d03c4ba`, `zh-colloq-mmchat-b2b35fee1b`, `zh-colloq-mmchat-b6ffdd8127`, `zh-colloq-mmchat-bd97336af1`, `zh-colloq-mmchat-bf0707487d`, `zh-colloq-mmchat-bf2225d065`, `zh-colloq-mmchat-c2375df43c`, `zh-colloq-mmchat-c5614bb07b`, `zh-colloq-mmchat-c6f4f87c5e`, `zh-colloq-mmchat-c8890815cc`, `zh-colloq-mmchat-c9c03eeba5`, `zh-colloq-mmchat-d26af7384a`, `zh-colloq-mmchat-d9c9c23028`, `zh-colloq-mmchat-d9f6ea74ac`, `zh-colloq-mmchat-dd0ef4a8f7`, `zh-colloq-mmchat-de8fbf0456`, `zh-colloq-mmchat-e133066a4f`, `zh-colloq-mmchat-e65967174a`, `zh-colloq-mmchat-e94ffe5af2`, `zh-colloq-mmchat-ed5bc22566`, `zh-colloq-mmchat-ef682ce054`, `zh-colloq-mmchat-ef861fdabe`, `zh-colloq-mmchat-f023615916`, `zh-colloq-mmchat-fa85ca7fb5`, `zh-colloq-mmchat-fb48e3b646`, `zh-colloq-r1-04d7c8e912`, `zh-colloq-r1-057321dd72`, `zh-colloq-r1-08afc5c793`, `zh-colloq-r1-0f488a2785`, `zh-colloq-r1-0fda76ccd8`, `zh-colloq-r1-12ca5b1ee9`, `zh-colloq-r1-1727b07981`, `zh-colloq-r1-1a6ed2dc95`, `zh-colloq-r1-1b260df445`, `zh-colloq-r1-1b471f0328`, `zh-colloq-r1-1c9c29c516`, `zh-colloq-r1-237f7c1614`, `zh-colloq-r1-25be76b753`, `zh-colloq-r1-2628a7f8cb`, `zh-colloq-r1-292f25d89f`, `zh-colloq-r1-2c7bcffe7d`, `zh-colloq-r1-2fe5b6c550`, `zh-colloq-r1-304a531cd6`, `zh-colloq-r1-34cda9e846`, `zh-colloq-r1-39622594ef`, `zh-colloq-r1-3b523bedac`, `zh-colloq-r1-41e8a384f8`, `zh-colloq-r1-47877b3b5b`, `zh-colloq-r1-479548cc53`, `zh-colloq-r1-4b5e1e52bd`, `zh-colloq-r1-542d589ad5`, `zh-colloq-r1-56b1b11efe`, `zh-colloq-r1-57e02d9140`, `zh-colloq-r1-5c041467ab`, `zh-colloq-r1-5e2f852b4f`, `zh-colloq-r1-60578e2e5d`, `zh-colloq-r1-607e14cdc5`, `zh-colloq-r1-62a554db74`, `zh-colloq-r1-63458306ec`, `zh-colloq-r1-635e73e7ac`, `zh-colloq-r1-63d8b85eb0`, `zh-colloq-r1-65a022f2f9`, `zh-colloq-r1-689d97fa2f`, `zh-colloq-r1-709f6a0d8b`, `zh-colloq-r1-70c0a441fe`, `zh-colloq-r1-71af24a1e1`, `zh-colloq-r1-729f6ac3e9`, `zh-colloq-r1-73dd0c1b3c`, `zh-colloq-r1-74db6d836a`, `zh-colloq-r1-75742f9bea`, `zh-colloq-r1-7d86e19cee`, `zh-colloq-r1-8112940dab`, `zh-colloq-r1-8296c5d518`, `zh-colloq-r1-8a36591138`, `zh-colloq-r1-8e7752fd4e`, `zh-colloq-r1-8ef7b918d1`, `zh-colloq-r1-8f07f2b8d4`, `zh-colloq-r1-91123e07d5`, `zh-colloq-r1-93b32e6e93`, `zh-colloq-r1-9b17afe466`, `zh-colloq-r1-a278e6c0e7`, `zh-colloq-r1-a31fc71863`, `zh-colloq-r1-a3a83d595d`, `zh-colloq-r1-ab058bc667`, `zh-colloq-r1-b252a45b39`, `zh-colloq-r1-b37172e882`, `zh-colloq-r1-b4243eae0c`, `zh-colloq-r1-b48f21290c`, `zh-colloq-r1-b4ffe2cfbf`, `zh-colloq-r1-b5a0350159`, `zh-colloq-r1-b7d128bba7`, `zh-colloq-r1-b8a0b82f3b`, `zh-colloq-r1-bd45ce2333`, `zh-colloq-r1-c1e733a4a7`, `zh-colloq-r1-c2e611a9e6`, `zh-colloq-r1-c82b7367ce`, `zh-colloq-r1-c8ea4c8004`, `zh-colloq-r1-c8fa038a60`, `zh-colloq-r1-ca6d4e6bf5`, `zh-colloq-r1-ca6fca89a9`, `zh-colloq-r1-cb57187733`, `zh-colloq-r1-cc481cb7fd`, `zh-colloq-r1-cf0567616f`, `zh-colloq-r1-d092361966`, `zh-colloq-r1-d50bfbee44`, `zh-colloq-r1-d7aa1ebde9`, `zh-colloq-r1-d838339846`, `zh-colloq-r1-d9c354a576`, `zh-colloq-r1-dd5a49bf19`, `zh-colloq-r1-e5383a4e50`, `zh-colloq-r1-e85df7a098`, `zh-colloq-r1-e966f4147d`, `zh-colloq-r1-ed6fe5349f`, `zh-colloq-r1-ee60cbdbbf`, `zh-colloq-r1-ef34765894`, `zh-colloq-r1-f00589b91c`, `zh-colloq-r1-f46e572b3e`, `zh-colloq-r1-f5a48ec776`
- More flips (`224` clusters): `zh-colloq-douban-026b7e105a`, `zh-colloq-douban-02bbbeb79c`, `zh-colloq-douban-050e3eac13`, `zh-colloq-douban-0961dcf8f1`, `zh-colloq-douban-13a4d215ae`, `zh-colloq-douban-17eed8e3e8`, `zh-colloq-douban-185fd5476a`, `zh-colloq-douban-1c8be8c362`, `zh-colloq-douban-29b281c049`, `zh-colloq-douban-2e436d08c7`, `zh-colloq-douban-2e80d06fa6`, `zh-colloq-douban-2ecd1c2cd9`, `zh-colloq-douban-3152ce96b1`, `zh-colloq-douban-36466867d1`, `zh-colloq-douban-3f4219b7d4`, `zh-colloq-douban-4d83e7f3d7`, `zh-colloq-douban-4dbffceb6a`, `zh-colloq-douban-5336feb810`, `zh-colloq-douban-53cce564e5`, `zh-colloq-douban-542dc164e5`, `zh-colloq-douban-55c75f04f5`, `zh-colloq-douban-6755730144`, `zh-colloq-douban-6812ffa459`, `zh-colloq-douban-6910174f8a`, `zh-colloq-douban-7bae887fb4`, `zh-colloq-douban-7bccceaca6`, `zh-colloq-douban-7dcf3f4d0a`, `zh-colloq-douban-80c1bcb61f`, `zh-colloq-douban-82ac19047c`, `zh-colloq-douban-880e1f0ae6`, `zh-colloq-douban-882645df11`, `zh-colloq-douban-8a36768577`, `zh-colloq-douban-9608705d63`, `zh-colloq-douban-9c5f5c366e`, `zh-colloq-douban-9dc03c6ebc`, `zh-colloq-douban-a5516c291f`, `zh-colloq-douban-a7e97ecdaf`, `zh-colloq-douban-a835b21add`, `zh-colloq-douban-ad8048a674`, `zh-colloq-douban-aee1f747a9`, `zh-colloq-douban-b62d6ecc30`, `zh-colloq-douban-b85c90caa2`, `zh-colloq-douban-b8d9bbd817`, `zh-colloq-douban-c5d77f248e`, `zh-colloq-douban-c8f441060f`, `zh-colloq-douban-cd9fc46fc5`, `zh-colloq-douban-cdd4e50325`, `zh-colloq-douban-d5a47d1475`, `zh-colloq-douban-de87db2d30`, `zh-colloq-douban-e41d7b2070`, `zh-colloq-douban-e4362a44aa`, `zh-colloq-douban-efcbbc591a`, `zh-colloq-douban-f5c110127a`, `zh-colloq-douban-f68a8f6db7`, `zh-colloq-douban-f7f585e8c8`, `zh-colloq-lccc-052a114119`, `zh-colloq-lccc-082d516916`, `zh-colloq-lccc-0cbb828264`, `zh-colloq-lccc-0d31932e8c`, `zh-colloq-lccc-11379388ed`, `zh-colloq-lccc-123c27391a`, `zh-colloq-lccc-12d8b9156c`, `zh-colloq-lccc-185dcfc998`, `zh-colloq-lccc-186c8bfd49`, `zh-colloq-lccc-1897c0596e`, `zh-colloq-lccc-1b3df61a3f`, `zh-colloq-lccc-1ef6dc5760`, `zh-colloq-lccc-1f11232376`, `zh-colloq-lccc-2390e0551c`, `zh-colloq-lccc-27aca776f2`, `zh-colloq-lccc-2a0f11443c`, `zh-colloq-lccc-2ab62d2a94`, `zh-colloq-lccc-2f3ce22315`, `zh-colloq-lccc-2fd73a8cc3`, `zh-colloq-lccc-34b350e3a7`, `zh-colloq-lccc-40dc21eb7d`, `zh-colloq-lccc-46b55c9b31`, `zh-colloq-lccc-4c5f63fa0a`, `zh-colloq-lccc-53f47ac0f6`, `zh-colloq-lccc-5495a462b5`, `zh-colloq-lccc-5569435b38`, `zh-colloq-lccc-56941dfb02`, `zh-colloq-lccc-5c0137bfc9`, `zh-colloq-lccc-5d2abfa0f8`, `zh-colloq-lccc-629dbbe417`, `zh-colloq-lccc-62a9b007a4`, `zh-colloq-lccc-6457821325`, `zh-colloq-lccc-654fdc10f9`, `zh-colloq-lccc-672e22a128`, `zh-colloq-lccc-682f5cf2a3`, `zh-colloq-lccc-689daa3fed`, `zh-colloq-lccc-6c2905e04b`, `zh-colloq-lccc-6fc1501526`, `zh-colloq-lccc-74be0dd98d`, `zh-colloq-lccc-7501ebd6bf`, `zh-colloq-lccc-76eede29bb`, `zh-colloq-lccc-7b01e4aa11`, `zh-colloq-lccc-7daace80d9`, `zh-colloq-lccc-7ec4f7102d`, `zh-colloq-lccc-8589563f62`, `zh-colloq-lccc-8b134fc7e2`, `zh-colloq-lccc-8cd42485c3`, `zh-colloq-lccc-8db8b4b4b6`, `zh-colloq-lccc-909529853b`, `zh-colloq-lccc-952737aedb`, `zh-colloq-lccc-96364046ff`, `zh-colloq-lccc-9728ddd6f8`, `zh-colloq-lccc-9aa706db0b`, `zh-colloq-lccc-9d0d5cfed9`, `zh-colloq-lccc-a023609436`, `zh-colloq-lccc-a38aa91ab6`, `zh-colloq-lccc-a547766ddc`, `zh-colloq-lccc-a93c152d28`, `zh-colloq-lccc-ad3f18700b`, `zh-colloq-lccc-ad55be2429`, `zh-colloq-lccc-ada59336d4`, `zh-colloq-lccc-ae81d3a471`, `zh-colloq-lccc-af3644c9f4`, `zh-colloq-lccc-b6239a1c39`, `zh-colloq-lccc-b81a862238`, `zh-colloq-lccc-c41290088d`, `zh-colloq-lccc-cddb45e7be`, `zh-colloq-lccc-d4a4f0d1f4`, `zh-colloq-lccc-d7871a237e`, `zh-colloq-lccc-d9a84c6474`, `zh-colloq-lccc-db94fbb7a1`, `zh-colloq-lccc-df3656a6a6`, `zh-colloq-lccc-e193197214`, `zh-colloq-lccc-e1e96fd48a`, `zh-colloq-lccc-e54c5f7f87`, `zh-colloq-lccc-eac730b23e`, `zh-colloq-lccc-ec1ec17678`, `zh-colloq-lccc-f037b020ec`, `zh-colloq-lccc-f533830d87`, `zh-colloq-lccc-fcb8bdb3c0`, `zh-colloq-mmchat-019b53004d`, `zh-colloq-mmchat-0aeafa7518`, `zh-colloq-mmchat-18c7dfec89`, `zh-colloq-mmchat-1f5b180274`, `zh-colloq-mmchat-1ff229e7ae`, `zh-colloq-mmchat-258998531b`, `zh-colloq-mmchat-2bc7002b66`, `zh-colloq-mmchat-32c0d2408d`, `zh-colloq-mmchat-3880ec22be`, `zh-colloq-mmchat-42cddc8e00`, `zh-colloq-mmchat-45c3309711`, `zh-colloq-mmchat-46ac9662b0`, `zh-colloq-mmchat-47a908bdc8`, `zh-colloq-mmchat-492162e75b`, `zh-colloq-mmchat-4ad81ba9ab`, `zh-colloq-mmchat-4bc458c33d`, `zh-colloq-mmchat-528a71da44`, `zh-colloq-mmchat-531daec400`, `zh-colloq-mmchat-540888df9e`, `zh-colloq-mmchat-59547c00d7`, `zh-colloq-mmchat-60e0496784`, `zh-colloq-mmchat-6263e46d28`, `zh-colloq-mmchat-679dee368b`, `zh-colloq-mmchat-67bad9769a`, `zh-colloq-mmchat-6b3ee9e531`, `zh-colloq-mmchat-6d8433b066`, `zh-colloq-mmchat-6ebb75deab`, `zh-colloq-mmchat-70ab4cbbfb`, `zh-colloq-mmchat-7e24ea9e90`, `zh-colloq-mmchat-896ed23939`, `zh-colloq-mmchat-940055b804`, `zh-colloq-mmchat-9b7f5d8c2c`, `zh-colloq-mmchat-a7e9df8764`, `zh-colloq-mmchat-bfc49a615c`, `zh-colloq-mmchat-cdd89a9ffd`, `zh-colloq-mmchat-e8fe008070`, `zh-colloq-mmchat-f7a45ccda6`, `zh-colloq-r1-0cbcdbdc66`, `zh-colloq-r1-0f1695a730`, `zh-colloq-r1-149949623b`, `zh-colloq-r1-15d33aea17`, `zh-colloq-r1-198cbe0de0`, `zh-colloq-r1-20cd5dcd1a`, `zh-colloq-r1-23b613b606`, `zh-colloq-r1-24070d9796`, `zh-colloq-r1-2ef76211e7`, `zh-colloq-r1-2f2529ed1f`, `zh-colloq-r1-31a3614ac1`, `zh-colloq-r1-33a38e996e`, `zh-colloq-r1-3a3993ff38`, `zh-colloq-r1-42ba21236e`, `zh-colloq-r1-528aff79d5`, `zh-colloq-r1-53d1bbaf8f`, `zh-colloq-r1-5464288ef5`, `zh-colloq-r1-69e12d303c`, `zh-colloq-r1-6c17753bf8`, `zh-colloq-r1-6e6517bafb`, `zh-colloq-r1-7594c79435`, `zh-colloq-r1-75fb4f5f17`, `zh-colloq-r1-7b03531843`, `zh-colloq-r1-7b4bda9c90`, `zh-colloq-r1-80989213fd`, `zh-colloq-r1-905e571d39`, `zh-colloq-r1-914a76455a`, `zh-colloq-r1-93e52f2064`, `zh-colloq-r1-97b5eb9b8c`, `zh-colloq-r1-98cffab51e`, `zh-colloq-r1-9e6ec8ceac`, `zh-colloq-r1-9e951d793c`, `zh-colloq-r1-a0733d2a5a`, `zh-colloq-r1-a5221d90d8`, `zh-colloq-r1-a5e7cdc29a`, `zh-colloq-r1-a6da0220e7`, `zh-colloq-r1-ab1aff73a9`, `zh-colloq-r1-b57b38fa38`, `zh-colloq-r1-b7eaf6eb27`, `zh-colloq-r1-ba2a44728b`, `zh-colloq-r1-c74644260d`, `zh-colloq-r1-c8a4b6a1e9`, `zh-colloq-r1-cad389b29b`, `zh-colloq-r1-cfa68be88d`, `zh-colloq-r1-d0e3a9dcbf`, `zh-colloq-r1-d1c0c76f3c`, `zh-colloq-r1-d352f38bd0`, `zh-colloq-r1-dc29b7e0df`, `zh-colloq-r1-df1ea62ee1`, `zh-colloq-r1-e4c4e156c9`, `zh-colloq-r1-e8ed97a697`, `zh-colloq-r1-fb247c4a03`

## Online sliding results (`colloq-r2` test)

### 1. Primary `cons_s7` (`rs-p05` vs `inc-kl-r2` vs descriptive `inc-kl-r2-s2`)

**`rs-p05` (`rsp05_cons_s7`)**

| Form | n | Final Top-1 | Transitions | `Flip ≥1c` | `Flip ≥2c` | `A→B→A` | Mean rows/key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4,710 | 1,846 (`39.19%`) | 70,843 | 19,113 (`26.98%`) | 9,877 (`13.94%`) | `79.94%` | `68.19` |
| full | 797 | 600 (`75.28%`) | 17,870 | 3,013 (`16.86%`) | 908 (`5.08%`) | `86.95%` | `85.80` |
| mixed | 3,116 | 1,122 (`36.01%`) | 47,067 | 13,670 (`29.04%`) | 7,397 (`15.72%`) | `81.45%` | `68.84` |
| initials | 797 | 124 (`15.56%`) | 5,906 | 2,430 (`41.14%`) | 1,572 (`26.62%`) | `67.00%` | `48.02` |

**`inc-kl-r2` (`inc_kl_r2_cons_s7`)**

| Form | n | Final Top-1 | Transitions | `Flip ≥1c` | `Flip ≥2c` | `A→B→A` | Mean rows/key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4,710 | 1,881 (`39.94%`) | 70,843 | 17,938 (`25.32%`) | 9,543 (`13.47%`) | `78.58%` | `68.15` |
| full | 797 | 606 (`76.04%`) | 17,870 | 2,802 (`15.68%`) | 934 (`5.23%`) | `86.70%` | `85.77` |
| mixed | 3,116 | 1,154 (`37.03%`) | 47,067 | 12,910 (`27.43%`) | 7,169 (`15.23%`) | `80.49%` | `68.80` |
| initials | 797 | 121 (`15.18%`) | 5,906 | 2,226 (`37.69%`) | 1,440 (`24.38%`) | `62.99%` | `47.99` |

**`inc-kl-r2-s2` (descriptive, `inc_kl_r2_cons_s7`)**

| Form | n | Final Top-1 | Transitions | `Flip ≥1c` | `Flip ≥2c` | `A→B→A` | Mean rows/key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4,710 | 1,866 (`39.62%`) | 70,843 | 17,911 (`25.28%`) | 9,543 (`13.47%`) | `78.28%` | `68.16` |
| full | 797 | 603 (`75.66%`) | 17,870 | 2,759 (`15.44%`) | 914 (`5.11%`) | `85.95%` | `85.79` |
| mixed | 3,116 | 1,141 (`36.62%`) | 47,067 | 12,895 (`27.40%`) | 7,161 (`15.21%`) | `80.30%` | `68.82` |
| initials | 797 | 122 (`15.31%`) | 5,906 | 2,257 (`38.22%`) | 1,468 (`24.86%`) | `62.74%` | `47.95` |

`inc-kl-r2-s2` vs `rs-p05`: `Flip ≥1c` `-1,202` (`-1.70` pt, 407 improved / 232 worsened, `p = 5.00e-05`); final Top-1 `+20` (`+0.42` pt, `+100/−80`, `p = 0.277`).

### 2. Descriptive `cons_s6` (`rs-p05` vs `inc-kl-r2`)

**`rs-p05` (`rsp05_cons_s6`)**

| Form | n | Final Top-1 | Transitions | `Flip ≥1c` | `Flip ≥2c` | `A→B→A` | Mean rows/key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4,710 | 1,835 (`38.96%`) | 70,843 | 18,854 (`26.61%`) | 9,517 (`13.43%`) | `79.96%` | `67.39` |
| full | 797 | 601 (`75.41%`) | 17,870 | 3,040 (`17.01%`) | 898 (`5.03%`) | `87.08%` | `84.51` |
| mixed | 3,116 | 1,117 (`35.85%`) | 47,067 | 13,428 (`28.53%`) | 7,094 (`15.07%`) | `81.68%` | `68.04` |
| initials | 797 | 117 (`14.68%`) | 5,906 | 2,386 (`40.40%`) | 1,525 (`25.82%`) | `66.12%` | `47.73` |

**`inc-kl-r2` (`inc_kl_r2_cons_s6`)**

| Form | n | Final Top-1 | Transitions | `Flip ≥1c` | `Flip ≥2c` | `A→B→A` | Mean rows/key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 4,710 | 1,853 (`39.34%`) | 70,843 | 17,699 (`24.98%`) | 9,192 (`12.98%`) | `78.41%` | `67.35` |
| full | 797 | 603 (`75.66%`) | 17,870 | 2,834 (`15.86%`) | 915 (`5.12%`) | `87.20%` | `84.48` |
| mixed | 3,116 | 1,134 (`36.39%`) | 47,067 | 12,687 (`26.96%`) | 6,903 (`14.67%`) | `80.30%` | `68.00` |
| initials | 797 | 116 (`14.55%`) | 5,906 | 2,178 (`36.88%`) | 1,374 (`23.26%`) | `62.23%` | `47.65` |

`inc-kl-r2` vs `rs-p05` (`cons_s6`): `Flip ≥1c` `-1,155` (`-1.63` pt, 400 improved / 232 worsened, `p = 5.00e-05`); final Top-1 `+18` (`+0.38` pt, `+101/−83`, `p = 0.357`).

## Full-decode results (λ = 1.6, gen Top-1 / gen Top-3 / self-rescored Top-1)

### 1. `ime-pinyin-zh-colloq-v1-r2` test (797 sentences / 4,710 inputs)

| Form | n | `colloq-c40` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` (desc.) |
| --- | ---: | --- | --- | --- | --- |
| all | 4,710 | `36.3 / 49.6 / 41.8` | `36.6 / 49.8 / 42.4` | `37.7 / 50.7 / 42.4` | `37.4 / 50.8 / 42.6` |
| full | 797 | `73.0 / 85.6 / 78.2` | `73.9 / 85.7 / 77.9` | `75.5 / 85.7 / 78.2` | `74.8 / 86.1 / 78.0` |
| mixed | 3,116 | `32.5 / 46.9 / 39.0` | `32.4 / 47.1 / 39.8` | `33.7 / 48.1 / 39.9` | `33.2 / 48.2 / 40.1` |
| initials | 797 | `14.8 / 24.1 / 16.6` | `15.6 / 24.1 / 16.8` | `15.6 / 25.8 / 16.7` | `16.2 / 26.1 / 17.1` |

Descriptive paired: vs `colloq-c40`, `inc-kl-r2` `+0.57` pt (`+100/−73`, `p = 0.09`), `inc-kl-r2-s2` `+0.79` pt (`+117/−80`, `p = 0.0501`); `inc-kl-r2-s2` vs `rs-p05` `+0.28` pt (`+88/−75`, `p = 0.456`).

### 2. `ime-pinyin-zh-v1-r2` test (564 sentences / 3,372 inputs)

| Form | n | `colloq-c40` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` (desc.) |
| --- | ---: | --- | --- | --- | --- |
| all | 3,372 | `43.4 / 58.9 / 54.0` | `43.4 / 59.2 / 54.4` | `43.8 / 59.2 / 54.3` | `43.9 / 59.5 / 54.1` |
| full | 564 | `79.4 / 91.1 / 85.5` | `79.3 / 91.5 / 86.7` | `79.6 / 91.8 / 86.3` | `78.7 / 91.1 / 86.5` |
| mixed | 2,244 | `40.0 / 57.4 / 52.5` | `40.0 / 57.2 / 52.6` | `40.5 / 57.3 / 52.8` | `40.6 / 57.7 / 52.3` |
| initials | 564 | `20.7 / 32.8 / 28.7` | `21.1 / 34.8 / 28.9` | `21.5 / 34.0 / 28.4` | `22.0 / 35.3 / 28.7` |

Descriptive paired: vs `colloq-c40`, `inc-kl-r2` `+0.27` pt (`+64/−55`, `p = 0.549`), `inc-kl-r2-s2` `+0.06` pt (`+74/−72`, `p = 0.944`); `inc-kl-r2-s2` vs `rs-p05` `-0.27` pt (`+48/−57`, `p = 0.503`).

### 3. `ime-pinyin-zh-newword-v1` test (λ = 1.6)

| Subset | Clusters | n | Metric | `colloq-c40` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` (desc.) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `B` (context reuse) | 156 | 934 | rescored Top-1 | 24.7 | 31.2 | 30.7 | 29.9 |
| `B` (context reuse) | 156 | 934 | new-word hit | 57.4 | 73.7 | 74.2 | 74.4 |
| `A` (no context) | 157 | 940 | rescored Top-1 | 2.6 | 2.6 | 2.8 | 2.7 |
| `A` (no context) | 157 | 940 | new-word hit | 6.0 | 6.4 | 6.1 | 5.6 |
| `A+B` | 157 | 1,874 | rescored Top-1 | 13.6 | 16.8 | 16.7 | 16.2 |
| `A+B` | 157 | 1,874 | new-word hit | 31.6 | 39.9 | 40.0 | 39.9 |
| `o` (original) | 157 | 934 | rescored Top-1 | 25.4 | 26.1 | 26.1 | 26.1 |

`inc-kl-r2-s2` vs `rs-p05` (descriptive): `B` `-1.28` pt (`+9/−21`, `p = 0.0577`); `o` `0.00` pt (`+14/−14`, `p = 1.00`).

## `ime-standard-zh-v1-r1` `blind` rerank (0 fallbacks)

| Track | n | `in_pool` | `vimeml-tiny-zh-v1` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` (desc.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` | 1,445 | 1,407 | `1,355` (`93.77%`, MRR `0.9542`) | `1,363` (`94.33%`, MRR `0.9567`) | **`1,367` (`94.60%`, MRR `0.9581`)** | `1,365` (`94.46%`, MRR `0.9574`) |
| `abbrev` (desc.) | 964 | 401 | `337` (`34.96%`, MRR `0.3767`) | `336` (`34.85%`, MRR `0.3760`) | `333` (`34.54%`, MRR `0.3746`) | `336` (`34.85%`, MRR `0.3759`) |

Descriptive paired (exact two-sided McNemar): `full` `s2` vs `v1` `+22/−12` (`p = 0.121`), `s2` vs `rs-p05` `+2/−0` (`p = 0.5`), `rs-p05` vs `v1` `+20/−12` (`p = 0.215`); `abbrev` `inc-kl-r2` vs `v1` `+14/−18` (`p = 0.597`), `inc-kl-r2` vs `rs-p05` `+1/−4` (`p = 0.375`).

## `r2` development splits (descriptive, gen Top-1 / gen Top-3 / self-rescored Top-1)

**`ime-pinyin-zh-colloq-v1-r2` development** (788 sentences / 4,638 inputs)

| Form | n | `colloq-c40` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 4,638 | `34.2 / 46.9 / 38.3` | `34.2 / 46.6 / 38.6` | `34.5 / 47.6 / 38.9` | `34.5 / 47.4 / 38.9` |
| full | 788 | `68.7 / 83.9 / 74.2` | `68.7 / 83.0 / 75.1` | `68.5 / 83.5 / 74.5` | `69.0 / 83.4 / 75.4` |
| mixed | 3,062 | `30.2 / 43.2 / 34.8` | `30.2 / 43.0 / 35.1` | `30.6 / 44.3 / 35.7` | `30.7 / 43.8 / 35.3` |
| initials | 788 | `15.0 / 24.1 / 16.2` | `15.2 / 24.2 / 16.0` | `15.5 / 24.6 / 16.1` | `15.1 / 25.3 / 16.4` |

**`ime-pinyin-zh-v1-r2` development** (559 sentences / 3,346 inputs)

| Form | n | `colloq-c40` | `rs-p05` | `inc-kl-r2` | `inc-kl-r2-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 3,346 | `40.2 / 54.5 / 49.7` | `40.2 / 54.8 / 49.9` | `40.9 / 55.3 / 50.3` | `41.4 / 55.3 / 49.8` |
| full | 559 | `75.1 / 91.8 / 83.9` | `75.0 / 91.8 / 85.0` | `76.7 / 92.3 / 84.6` | `77.6 / 91.6 / 84.8` |
| mixed | 2,228 | `37.0 / 52.2 / 47.7` | `37.1 / 52.6 / 47.8` | `37.4 / 53.1 / 48.3` | `38.1 / 53.3 / 47.6` |
| initials | 559 | `17.9 / 26.3 / 23.6` | `17.5 / 26.8 / 22.9` | `18.8 / 27.2 / 24.2` | `18.2 / 27.2 / 23.8` |

## Verdict and next steps

`inc-kl-r2` (SHA256 `9d743340…ba54`) with single-branch consensus sliding (`cons_s7_cb06`, `cont_id = 37`) passes preregistered H1 and Guards 1–6; `cons_s6` and second seed `inc-kl-r2-s2` replicate the `Flip ≥1c` reduction (`−1.63` / `−1.70` pt, `p = 5.00e-05`). Cleared to replace `rs-p05` in Vime and update `Voltline/vimeml-zh-v2` `20m/`. The `r2` test splits now count as opened twice.
