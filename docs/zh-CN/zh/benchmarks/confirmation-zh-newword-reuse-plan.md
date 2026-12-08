# rs-p05 test 确认计划（新词复用，`vimeml-zh-v2-20m`）

> 已于 2026-12-08 执行（run-01），判定通过，详见[确认报告](../reports/zh-newword-reuse-confirmation-20261208/report.md)。

2026-12-08 起草，在构建 r2 test 之前提交（预注册）。本文是参考文本，英文版见 [docs/zh/benchmarks/confirmation-zh-newword-reuse-plan.md](../../../zh/benchmarks/confirmation-zh-newword-reuse-plan.md)。

## 要回答的问题

[新词复用增强计划](../training/training-zh-newword-reuse-plan.md)的胜出臂 `rs-p05` 能否取代线上的 `colloq-c40` 作为 `vimeml-zh-v2-20m`：

- 在没见过的 test 句子上，上文提过的新词是否排得更好？
- 在口语集、公开拼音集和不含新词的原句上，是否没有显著退步？

development 结果（相对 `nw-ctrl`）：新词集 B 子集重排 Top-1 +6.0 点（p = 5e-05），第二个 seed +6.4 点；守门 1–4 均在 0.5 点以内且不显著。Mac Core ML 对齐已通过（[mac-zh-v2-20m-rs-p05.md](../mac/mac-zh-v2-20m-rs-p05.md)）。

## 比较对象

`colloq-c40`（线上，sha256 `0ec5ffb1…1027`）→ `rs-p05`（sha256 `31f52f2b…8cbc`）。两边都用自己的分数重打分，λ = 1.6，搜索与 development 相同（Vime 搜索，每个按键位置 beam 16，前 10）。

`nw-ctrl` 和 `rs-p05-s2` 只作描述。

## 测试集（Phase 0d 新建，本次首次打开）

按 [Loop20M-v2 计划](../training/training-zh-loop20m-v2-plan.md)第 4.1 节构建并冻结：

- **`ime-pinyin-zh-colloq-v1-r2`**：r1 同一管线（`prepare_pinyin_colloq_zh.py`），新种子 `20261208`，排除 r1 两个 split 用过的每个对话与文档；不取贴吧，配额 lccc 600、r1 600、豆瓣 400、MMChat 400。
- **`ime-pinyin-zh-v1-r2`**：r1 同一管线（`prepare_pinyin_ime_zh.py`），新种子 `20261208`，排除 r1 两个 split 用过的每个对话。
- 两者都与全部训练语料做重叠筛查后冻结，development 与 test 各一半。训练语料包括 export-r1、export-r2 的 train、三份口语导出、lccc-v2 train、chat-ext-v2 三个 train，覆盖 `rs-p05` 及其槽位、复用 store 读过的全部来源。
- **`ime-pinyin-zh-newword-v1` test 版**：`prepare_newword_zh.py build --split test`，来源为上面两个 r2 集的 test，同一种子 `20261206` 和同一评测预留词库；做同样的重叠筛查后冻结。

三份 manifest（只含计数和 sha256）在打开任何 test 之前提交。

## 假设与判定

检验是按句子簇的符号翻转检验，20,000 次置换，双侧，α = 0.05。

**主假设 H1**：新词集 test 版 **B 子集**全部输入，`colloq-c40` → `rs-p05`，重排 Top-1，差值 > 0 且 p < 0.05。

**守门**（都要满足，不出现差值 < 0 且 p < 0.05）：

1. `ime-pinyin-zh-colloq-v1-r2` test 全部输入，重排 Top-1；
2. `ime-pinyin-zh-v1-r2` test 全部输入，重排 Top-1；
3. 新词集 test 版 **o 子集**（原句，不替换），重排 Top-1。

只有一个主假设，不做多重比较校正。

**怎么读**：

- **通过**：`rs-p05` 成为 `vimeml-zh-v2-20m`。Vime 按 [c40 任务说明](../mac/mac-zh-v2-20m-colloq.md)的 Vime 部分替换同名资源，跑 fixture 门槛（显示 top 1 ≥ 123/125）和 iPhone 13 Pro 真机检查。
- **不通过**：`colloq-c40` 继续作为 `vimeml-zh-v2-20m`，r2 test 记为用过一次。

## 描述性报告（不作判定）

- 新词集 test 版 A、A+B 的重排 Top-1，A、B 的新词命中，按类别和按输入形态拆分；
- 两个 r2 test 按输入形态拆分的 Top-1、Top-3 和重排 Top-1；
- `nw-ctrl` 和 `rs-p05-s2` 对 `colloq-c40` 的同样配对表；
- 两个 r2 development 上的同样表格（r2 development 只作描述）。

## 执行

在集群上运行；test 文本只留在集群上不进 git 的目录中，报告只公开汇总数字。

1. 提交本计划和执行代码。运行时，脚本检查它们已提交且未修改，所有登记文件（三份 frozen manifest、两个 checkpoint）的 sha256 一致。
2. **预检**：重新生成 `rs-p05` 在 `ime-pinyin-zh-newword-v1` development 和 `ime-pinyin-zh-colloq-v1-r1` development 上的结果，逐条与复用计划判定时的结果比较重排 Top-1 命中。翻转超过 0.5% 的输入，或 Top-1 变动超过 0.2 个点，test 不打开。
3. 写入消耗记录，然后生成三份 test 上两边的结果，计算判定，写出 `summary.json`。
4. 只运行一次。技术故障在 `summary.json` 写出前中断运行时，可以按同一计划重跑，并记录在消耗记录中；不得为改变结果而重跑。

## 与 Loop20M-v2 的关系

r2 test 本是 Loop20M-v2 Phase 3 的确认集。本计划先用它一次。Loop20M-v2 之后的确认会是第二次使用，并以届时的线上模型为基线；如果本确认通过，基线就是 `rs-p05`。

## 局限

- 新词集的替换词是评测预留词和合成人名，B 子集的上下文是同类伙伴句换成同一个新词，与训练时的伙伴句复用同构（见复用计划第 7 节）。
- 只确认一个 seed（`rs-p05`）；`rs-p05-s2` 在 development 上与之一致，这里只作描述。
- 口语集读音是三种工具一致的自动读音，没有人工审核。
