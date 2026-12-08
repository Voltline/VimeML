# Test confirmation of rs-p05 (new-word reuse, 2026-12-08)

Run once under the [preregistered confirmation plan](../../benchmarks/confirmation-zh-newword-reuse-plan.md) (plan registered in `be06241`, runner code committed in `81700c8`) on the three Phase 0d r2 test sets opened here for the first time: **passed**. `rs-p05` (SHA256 `31f52f2b…`) is confirmed to replace `colloq-c40` (`0ec5ffb1…`) as `vimeml-zh-v2-20m`, following the [Mac handoff](../../mac/mac-zh-v2-20m-rs-p05.md) into Vime release. This report publishes summary numbers and cluster IDs only, never test texts or candidates. The Chinese version, [docs/zh-CN/zh/reports/zh-newword-reuse-confirmation-20261208/report.md](../../../zh-CN/zh/reports/zh-newword-reuse-confirmation-20261208/report.md), is the reference text.

- Preflight (`rs-p05` self-rescored at λ = 1.6 against the judged development rows from the [reuse plan](../../training/training-zh-newword-reuse-plan.md)):
  - `ime-pinyin-zh-newword-v1` development: 2,590 deduplicated keys (2,600 inputs), 0 flips, Top-1 movement 0.0 (pass);
  - `ime-pinyin-zh-colloq-v1-r1` development: 4,509 deduplicated keys (4,552 inputs), 0 flips, Top-1 movement 0.0 (pass).
- One run (`run-01`), the only finished attempt in `consumption.json` (`passed: true`), `summary.json` SHA256 `064ff9bb…`.

## Decision

Sentence-cluster sign-flip tests, 20,000 permutations, two-sided, α = 0.05, self-rescored at λ = 1.6:

| Condition | Clusters | Inputs | `colloq-c40` | `rs-p05` | Diff (`+/−`) | p | Verdict |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| H1: new-word test `B` | 156 | 934 | 24.7% | **31.2%** | `+6.4` (`+74/−14`) | `5e-05` | pass |
| Guard 1: `ime-pinyin-zh-colloq-v1-r2` test | 797 | 4,710 | 41.8% | **42.4%** | `+0.5` (`+91/−67`) | `0.15` | pass |
| Guard 2: `ime-pinyin-zh-v1-r2` test | 564 | 3,372 | 54.0% | **54.4%** | `+0.3` (`+74/−63`) | `0.50` | pass |
| Guard 3: new-word test `o` | 157 | 934 | 25.4% | **26.1%** | `+0.7` (`+20/−13`) | `0.49` | pass |

**H1 subset `B` net gained and net lost cluster IDs** (by net per-cluster Top-1 delta):

- Net positive (43 clusters): `zh-colloq-douban-123cbf32c4`, `zh-colloq-douban-200e9ba2e7`, `zh-colloq-douban-2bd33f7f2a`, `zh-colloq-douban-38a18eaa7f`, `zh-colloq-douban-6755730144`, `zh-colloq-douban-735e31e766`, `zh-colloq-douban-7bccceaca6`, `zh-colloq-douban-880e1f0ae6`, `zh-colloq-douban-99f6fe183b`, `zh-colloq-douban-f01b4beb21`, `zh-colloq-lccc-1868dc22a3`, `zh-colloq-lccc-62a9b007a4`, `zh-colloq-lccc-668c9c71e9`, `zh-colloq-lccc-7daace80d9`, `zh-colloq-lccc-a547766ddc`, `zh-colloq-lccc-af3644c9f4`, `zh-colloq-lccc-df4b339a44`, `zh-colloq-lccc-e373db465b`, `zh-colloq-lccc-e3b74f1165`, `zh-colloq-lccc-f311d9b8d8`, `zh-colloq-mmchat-237a6b7820`, `zh-colloq-mmchat-896ed23939`, `zh-colloq-mmchat-d26af7384a`, `zh-colloq-r1-08afc5c793`, `zh-colloq-r1-2c7bcffe7d`, `zh-colloq-r1-2e1fe1574b`, `zh-colloq-r1-3ad5d44392`, `zh-colloq-r1-5314ffb413`, `zh-colloq-r1-75496e7c57`, `zh-colloq-r1-7d86e19cee`, `zh-colloq-r1-f46e572b3e`, `zh-pin-cped-0d03772a01`, `zh-pin-cped-54db8c9d13`, `zh-pin-cped-b19feda269`, `zh-pin-cped-b74d2ff3ed`, `zh-pin-crosswoz-5cc0c865e7`, `zh-pin-crosswoz-c7c3a87c84`, `zh-pin-crosswoz-e2bc81791d`, `zh-pin-kdconv-3dfdb7fe96`, `zh-pin-kdconv-b4b0a84e03`, `zh-pin-risawoz-0e27ec18af`, `zh-pin-risawoz-333f1736dd`, `zh-pin-risawoz-e9f47e4da6`
- Net negative (8 clusters): `zh-colloq-douban-3181248c00`, `zh-colloq-douban-3851c7cc74`, `zh-colloq-lccc-6b903ab663`, `zh-colloq-r1-8296c5d518`, `zh-pin-cped-580a110637`, `zh-pin-cped-e8d05b4b09`, `zh-pin-crosswoz-a119f138bd`, `zh-pin-crosswoz-e8b5c7d169`

## Descriptive comparisons (not part of the decision)

None of the tables below affects the confirmation verdict; `nw-ctrl`, `rs-p05-s2`, and the two r2 development splits are descriptive only.

### 1. New-word test version: all four models (λ = 1.6)

| Subset | Clusters | Inputs | Metric | `colloq-c40` | `nw-ctrl` | `rs-p05` | `rs-p05-s2` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `B` (context reuse) | 156 | 934 | rescored Top-1 | 24.7 | 24.4 | **31.2** | **31.5** |
| `B` (context reuse) | 156 | 934 | new-word hit | 57.4 | 55.5 | **73.7** | **74.0** |
| `A` (no-context new word) | 157 | 940 | rescored Top-1 | 2.6 | 2.3 | 2.6 | 2.9 |
| `A` (no-context new word) | 157 | 940 | new-word hit | 6.0 | 5.5 | 6.4 | 6.3 |
| `A+B` | 157 | 1,874 | rescored Top-1 | 13.6 | 13.3 | **16.8** | **17.1** |
| `A+B` | 157 | 1,874 | new-word hit | 31.6 | 30.4 | **39.9** | **40.0** |
| `o` (original sentences) | 157 | 934 | rescored Top-1 | 25.4 | 25.8 | 26.1 | 26.3 |

Paired differences against `colloq-c40` (rescored Top-1 / new-word hit, `+/−`, cluster sign-flip p):

| Arm | `B` rescored Top-1 | `B` new-word hit | `A` rescored Top-1 | `A` new-word hit | `A+B` rescored Top-1 | `o` rescored Top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| `nw-ctrl` | `−0.3` (`+17/−20`, `0.79`) | `−1.9` (`+21/−39`, `0.072`) | `−0.2` (`+0/−2`, `0.50`) | `−0.4` (`+1/−5`, `0.23`) | `−0.3` (`+17/−22`, `0.60`) | `+0.4` (`+17/−13`, `0.70`) |
| `rs-p05` | `+6.4` (`+74/−14`, `5e-05`) | `+16.3` (`+163/−11`, `5e-05`) | `0.0` (`+5/−5`, `1.0`) | `+0.4` (`+8/−4`, `0.47`) | `+3.2` (`+79/−19`, `5e-05`) | `+0.7` (`+20/−13`, `0.49`) |
| `rs-p05-s2` | `+6.7` (`+78/−15`, `5e-05`) | `+16.6` (`+164/−9`, `5e-05`) | `+0.3` (`+5/−2`, `0.53`) | `+0.3` (`+7/−4`, `0.59`) | `+3.5` (`+83/−17`, `5e-05`) | `+1.0` (`+15/−6`, `0.14`) |

Breakdowns by slot class and input form (`B` / `A`, rescored Top-1 / new-word hit):

| Stratum | `B` n | `B`: `c40` / `nw-ctrl` / `rs-p05` / `rs-p05-s2` | `A` n | `A`: `c40` / `nw-ctrl` / `rs-p05` / `rs-p05-s2` |
| --- | ---: | --- | ---: | --- |
| class `PER` | 468 | `28.4 (60.7)` / `27.8 (58.3)` / `37.6 (85.7)` / `39.5 (87.4)` | 468 | `1.3 (2.6)` / `1.1 (1.9)` / `1.3 (2.8)` / `1.9 (2.4)` |
| class `LOC` | 258 | `19.8 (58.5)` / `19.8 (57.0)` / `24.0 (70.5)` / `23.6 (68.6)` | 258 | `2.7 (7.0)` / `2.7 (7.0)` / `3.1 (8.1)` / `3.1 (8.5)` |
| class `ORG` | — | — (single `ORG` sentence had no partner) | 6 | `50.0 (50.0)` / `50.0 (50.0)` / `33.3 (50.0)` / `33.3 (50.0)` |
| class `TERM` | 208 | `22.6 (48.6)` / `22.6 (47.1)` / `25.5 (50.5)` / `23.1 (50.5)` | 208 | `3.8 (11.1)` / `3.4 (10.6)` / `3.8 (11.1)` / `3.8 (11.1)` |
| `full` | 156 | `62.2 (87.2)` / `63.5 (87.2)` / `67.9 (94.9)` / `68.6 (94.9)` | 157 | `10.8 (14.6)` / `9.6 (12.7)` / `12.1 (15.9)` / `12.7 (16.6)` |
| `mixed` | 622 | `20.6 (58.2)` / `19.6 (56.1)` / `28.0 (74.9)` / `28.3 (75.2)` | 626 | `1.1 (5.3)` / `1.1 (5.1)` / `0.8 (5.6)` / `1.1 (5.3)` |
| `initials` | 156 | `3.8 (24.4)` / `4.5 (21.2)` / `7.1 (47.4)` / `7.1 (48.1)` | 157 | `0.0 (0.0)` / `0.0 (0.0)` / `0.0 (0.0)` / `0.0 (0.0)` |

### 2. Colloquial and public pinyin r2 test splits by input form

**`ime-pinyin-zh-colloq-v1-r2` test** (797 sentences, 4,710 inputs; gen Top-1 / gen Top-3 / self-rescored Top-1):

| Input form | n | `colloq-c40` | `nw-ctrl` | `rs-p05` | `rs-p05-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 4,710 | `36.3 / 49.6 / 41.8` | `37.2 / 50.2 / 42.4` | `36.6 / 49.8 / 42.4` | `36.7 / 49.9 / 41.9` |
| full pinyin | 797 | `73.0 / 85.6 / 78.2` | `73.3 / 85.4 / 78.7` | `73.9 / 85.7 / 77.9` | `73.8 / 86.2 / 77.9` |
| mixed abbreviation | 3,116 | `32.5 / 46.9 / 39.0` | `33.2 / 47.6 / 39.6` | `32.4 / 47.1 / 39.8` | `32.8 / 47.1 / 39.3` |
| all initials | 797 | `14.8 / 24.1 / 16.6` | `16.8 / 25.0 / 16.9` | `15.6 / 24.1 / 16.8` | `14.9 / 24.2 / 16.2` |

Paired self-rescored Top-1 vs `colloq-c40` on all inputs: `nw-ctrl` `+0.55` (`+102/−76`, `p = 0.12`), `rs-p05` `+0.51` (`+91/−67`, `p = 0.15`), `rs-p05-s2` `+0.04` (`+88/−86`, `p = 0.95`).

**`ime-pinyin-zh-v1-r2` test** (564 sentences, 3,372 inputs; gen Top-1 / gen Top-3 / self-rescored Top-1):

| Input form | n | `colloq-c40` | `nw-ctrl` | `rs-p05` | `rs-p05-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 3,372 | `43.4 / 58.9 / 54.0` | `43.3 / 58.8 / 54.0` | `43.4 / 59.2 / 54.4` | `43.8 / 59.8 / 54.2` |
| full pinyin | 564 | `79.4 / 91.1 / 85.5` | `78.9 / 91.3 / 85.3` | `79.3 / 91.5 / 86.7` | `79.8 / 92.0 / 85.1` |
| mixed abbreviation | 2,244 | `40.0 / 57.4 / 52.5` | `39.9 / 57.0 / 52.6` | `40.0 / 57.2 / 52.6` | `40.4 / 57.8 / 52.7` |
| all initials | 564 | `20.7 / 32.8 / 28.7` | `20.9 / 33.7 / 28.2` | `21.1 / 34.8 / 28.9` | `21.6 / 35.3 / 29.3` |

Paired self-rescored Top-1 vs `colloq-c40` on all inputs: `nw-ctrl` `−0.03` (`+69/−70`, `p = 1.0`), `rs-p05` `+0.33` (`+74/−63`, `p = 0.50`), `rs-p05-s2` `+0.18` (`+73/−67`, `p = 0.75`).

### 3. r2 development splits (descriptive only)

**`ime-pinyin-zh-colloq-v1-r2` development** (788 sentences, 4,638 inputs; gen Top-1 / gen Top-3 / self-rescored Top-1):

| Input form | n | `colloq-c40` | `nw-ctrl` | `rs-p05` | `rs-p05-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 4,638 | `34.2 / 46.9 / 38.3` | `34.2 / 47.1 / 38.6` | `34.2 / 46.6 / 38.6` | `34.0 / 46.9 / 38.4` |
| full pinyin | 788 | `68.7 / 83.9 / 74.2` | `69.0 / 83.9 / 74.5` | `68.7 / 83.0 / 75.1` | `69.3 / 83.5 / 74.2` |
| mixed abbreviation | 3,062 | `30.2 / 43.2 / 34.8` | `30.1 / 43.4 / 34.9` | `30.2 / 43.0 / 35.1` | `30.0 / 43.2 / 34.9` |
| all initials | 788 | `15.0 / 24.1 / 16.2` | `15.2 / 24.5 / 16.8` | `15.2 / 24.2 / 16.0` | `14.6 / 24.4 / 16.1` |

Paired vs `colloq-c40`: `nw-ctrl` `+0.22` (`+64/−54`, `p = 0.46`), `rs-p05` `+0.30` (`+78/−64`, `p = 0.36`), `rs-p05-s2` `+0.06` (`+64/−61`, `p = 0.89`).

**`ime-pinyin-zh-v1-r2` development** (559 sentences, 3,346 inputs; gen Top-1 / gen Top-3 / self-rescored Top-1):

| Input form | n | `colloq-c40` | `nw-ctrl` | `rs-p05` | `rs-p05-s2` |
| --- | ---: | --- | --- | --- | --- |
| all | 3,346 | `40.2 / 54.5 / 49.7` | `40.0 / 54.7 / 49.9` | `40.2 / 54.8 / 49.9` | `40.0 / 55.0 / 50.8` |
| full pinyin | 559 | `75.1 / 91.8 / 83.9` | `74.2 / 92.3 / 84.3` | `75.0 / 91.8 / 85.0` | `76.0 / 92.7 / 84.8` |
| mixed abbreviation | 2,228 | `37.0 / 52.2 / 47.7` | `36.7 / 52.1 / 48.1` | `37.1 / 52.6 / 47.9` | `36.5 / 52.8 / 49.2` |
| all initials | 559 | `17.9 / 26.3 / 23.6` | `18.6 / 27.5 / 22.7` | `17.5 / 26.8 / 22.9` | `17.9 / 26.3 / 23.3` |

Paired vs `colloq-c40`: `nw-ctrl` `+0.15` (`+63/−58`, `p = 0.76`), `rs-p05` `+0.15` (`+79/−74`, `p = 0.80`), `rs-p05-s2` `+1.05` (`+99/−64`, `p = 0.034`).

## Next

`rs-p05` (SHA256 `31f52f2b…8cbc`) has cleared both preregistered test confirmation and Mac Core ML / Vime branch verification ([mac-zh-v2-20m-rs-p05.md](../../mac/mac-zh-v2-20m-rs-p05.md)) to replace `colloq-c40` as `vimeml-zh-v2-20m`. The r2 test splits now count as used once, and any second confirmation under the [Loop20M-v2 plan](../../training/training-zh-loop20m-v2-plan.md) uses `rs-p05` as its baseline.
