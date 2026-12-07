# 词库提示增强计划（`vimeml-zh-v2-20m`）

2026-12-07 起草，训练前提交（预注册），衔接[新词槽位替换增强计划](training-zh-newword-plan.md)第 5.5 节。本文是参考文本，英文版见 [docs/zh/training/training-zh-lexicon-plan.md](../../../zh/training/training-zh-lexicon-plan.md)。

词表（12,288）和模型结构保持不变。训练和评测只读 development。

---

## 1. 背景与前序结论

1. [新词槽位替换增强计划](training-zh-newword-plan.md)在本地 [Vime 复刻](../../../../scripts/zh/vime_sim/) 上已测得：只将目标新词导入 Rime 用户词库几乎无效（134 条含词库词句子全拼 Top-1：`53.7% -> 54.5%`），而客户端线性加分会使有用词库收益与干扰词库损失基本抵消。
2. 新词槽位替换增强（无显式词库提示）让 `nw-s10` / `nw-s20` 在 `ime-pinyin-zh-newword-v1` `A+B` 上分别提升 `+1.6 / +2.4` 点（上文提及人名 `B` 全拼新词命中达 `95.2%–96.8%`），但因无提示时抬高生僻字先验，导致原句守门条件 1 下降 `0.9` 点、罕见术语 `TERM`（无上文时）提升有限，因此未能上线。
3. **假设**：若只在客户端按键匹配到用户词库候选时，在输入前缀显式放入最多 $K=6$ 个匹配词，并通过包含“命中真词 + 同音干扰词”和“纯同音干扰词拒抄”的混训样本微调，模型可同时做到：
   - 无提示时保持 `colloq-c40` 原有先验（不伤原句、口语和公开拼音集）；
   - 有词库命中时像在 `B` 集复用上文一样，把未知专名与罕见术语在首次输入即排到 Top-1；
   - 当匹配到的全是同音误导词时，依据语境拒绝错误词库候选。

---

## 2. 客户端检索与前缀提示格式（零词表改动）

### 2.1 提示格式与双头统一

使用词表中已有、且绝不会与正文混淆的单字节 token `<0x1E>`（`\x1e`，ID `38`）和 `<0x1F>`（`\x1f`，ID `39`），构造紧凑前缀拼在原有左侧上下文之前：

- **提示头**：`\x1e词1\x1f词2\x1e`（未命中任何词库词时为空字符串，输入与现网逐字节一致）；
- **Task 束搜索**：`[BOS, CTX] + encode(提示头 + 上下文) + [READ] + encode(按键) + [OUT] + y + [EOS]`；
- **纯 LM 重排**：`[BOS] + encode(提示头 + 上下文 + 候选)`（保留 `common_prefix` 公共前缀切分）。

因为 `\x1e` / `\x1f` 不在控制保留集 `{4, 5, 6}` 内、不会跨边界与汉字合并，且客户端最终打分 `gen + 1.6 × lm` 的两个头都看见完全相同的提示头与上下文。若总长接近 `128` token 上限，优先从左侧截断历史 `context`，极罕见情况下再裁剪提示词尾部。正文读入时先剥除 `\x1e` / `\x1f`，防止自然文本伪造提示头。

### 2.2 按键区间检索（`LexiconMatcher`）

为适配 `128` token 窗口且避免引入高误报噪音，客户端仅在当前按键串 `keys` 上做带音节边界约束的最小简拼动态规划匹配：

- 对 2–6 字汉字词表预展开全拼 / `zh/ch/sh` / 首字母拼法并记下简拼音节数；
- 在去除分隔符后的 `keys` 上算最小简拼前缀/后缀成本 `pref` / `suff`，总成本为 `tot`（全拼输入时 `tot = 0`，仅匹配全拼且完全落在音节边界上的词，容差 `slack = 0`；含简拼时 `slack = 1`）；
- 候选按 `(全拼匹配字数, 按键跨度, 词长)` 降序，取前 `max_words = 6` 个进入提示头。

---

## 3. 数据与训练样本（`mode = "lexicon"`）

在 `zh_pinyin_data` 新增 `mode = "lexicon"`（其余模式保持逐字节不变），对与 `slot` 相同的四份简化字语料来源（[data-zh-lex-base.toml](../../../../configs/zh/data-zh-lex-base.toml)、[colloq-r1](../../../../configs/zh/data-zh-lex-colloq-r1.toml)、[colloq-r2](../../../../configs/zh/data-zh-lex-colloq-r2.toml)、[chat2](../../../../configs/zh/data-zh-lex-chat2.toml)）分别生成 `plain`、`full`、`mixed`、`initials` 四个 store，种子为 `"<key>#lex"`，并作为 `ce_only = true` 的 `[[data.extra]]` 接入训练。

### 3.1 干扰词库构建与防泄漏隔离

- 在 worker 初始化时，从 `vime_pinyin.dict.yaml` 的 2–6 字简体词及 `zh-slot-lexicon` 训练集词表建立同音 / 同简拼干扰词索引；
- 严格剔除 `zh_slot` 预留的全部 10% 评测词及全部 2,000 个合成评测人名，训练阶段永不接触评测词。

### 3.2 三态混训比例与门禁

对含有效 `zh_slot` 槽位的段落，按以下权重抽样构造提示样本（若命中的段落含真词提示，以 `solo_probability = 0.20` 仅放真词，以 `0.80` 混入 1 至 `6 - |pos|` 个同音/同简拼干扰词并随机打乱）：

| 子类型 | 目标占比 | 提示栏内容 | 目标输出 $y$ | 训练用途 |
| --- | ---: | --- | --- | --- |
| `slot_hit` | `40%` | 槽位替换后的合成人名或罕见词 + 干扰词 | 替换后文本（Task + 纯文本） | 学零频陌生词与陌生组合按提示输出 |
| `real_hit` | `25%` | 原句真实存在的专名/低频词 + 干扰词 | 原始句 | 在不改变自然语言分布下从真词与干扰词中按语境二选一 |
| `noise_only` | `35%` | **纯同音/同简拼错误干扰词**（1–6 个） | **原始句**（拒绝提示词） | 训练模型识别并忽略读音撞车但不合语境的词库提示 |

- **`plain` 窗口损失掩码**：每个提示窗由 `[BOS] + 提示头 + <=100 body tokens (+ EOS)` 组成，`first = 1 + len(提示头 token)`。`joint_zh_pinyin.shifted` 自动跳过 `prefix_crop` 并将提示头全部标为 `-100`，仅对正文及上下文续写条件概率算交叉熵损失。
- **构建门禁**：四个 `zh-lex-*-12k` store 的 `hit` 样本占比（`slot_hit + real_hit`）须落在 `[0.55, 0.75]`，`noise_only` 占比须落在 `[0.25, 0.45]`，且 `preview.jsonl` 中预留评测词命中数为 `0`。

---

## 4. 训练臂

基于已完成的 `colloq-c40/final.pt`（SHA256 `0ec5ffb110fc3959534858fe1a931f4c177878daa8db33bea861c843ca1c1027`）继续训练 10,000 步（每次 512 样本，`per_kind` 归一化，各 kind 总数保持 `plain=160, full=96, mixed=128, initials=96, error=32`；LR `5e-5 -> 1e-5`，warmup `500`，seed `20261206`）：

| 臂 | 每步词库提示样本（`ce_only`） | 说明 |
| --- | --- | --- |
| `nw-ctrl` | `0` | 复用同起点、同超参、同 seed 的 10K 控制臂 |
| `lex-p15` | `77 / 512`（约 `15%`） | 按 c40 来源比例切分至 4 个 `zh-lex-*` store |
| `lex-p25` | `128 / 512`（`25%`） | 同上 |
| 胜出臂 `-s2` | 同胜出臂 | `seed = 20261207` |

---

## 5. 评测（仅读 `development`）

全部对比均以未开提示的 `nw-ctrl` 为基线，使用 `λ = 1.6` 自重排与句子簇符号翻转检验：

- **主指标**：在 `ime-pinyin-zh-newword-v1` development（`A+B`，`1,740` 条输入）上加载 `1,000` 词混合开发词库（含 `A` 的 146 个新词、`O` 的同音干扰词及预留评测填充词），测重排 Top-1 相对无提示 `nw-ctrl` 的提升，并同时报告 `A` / `B` / `PER` / `LOC` / `TERM` 及新词命中。
- **守门条件**（相对无提示 `nw-ctrl`，均不得显著下降（`diff < 0 且 p < 0.05`）且下降幅度不超过 `0.5` 个百分点）：
  1. **守门 1（空提示原句）**：`ime-pinyin-zh-newword-v1` `o`（860 输入）不带词库；
  2. **守门 2（空提示口语集）**：`ime-pinyin-zh-colloq-v1` development（4,552 输入）不带词库；
  3. **守门 3（空提示公开拼音集）**：`ime-pinyin-zh-v1` development（3,444 输入）不带词库；
  4. **守门 4a（集群同音干扰词库）**：
     - `ime-pinyin-zh-colloq-v1` development 加载同音干扰词库 `colloq-noise`（由口语集 Rime 次优同音词自动生成）；
     - `ime-pinyin-zh-newword-v1` `o` 子集加载 `newword-userdb`（对 `o` 原句仅命中同音干扰/填充词）。
  5. **守门 4b（本地 Vime 端到端，确定候选后再测）**：在本地 `vime_sim.py` 上同时启用 `librime` 干扰词库与 `--lexicon-prompt` 复测口语 development，相对无提示 `nw-ctrl` 不得显著下降且降幅 `≤ 0.5` 点。
- **参考指标（只描述，不参与决策）**：
  - `ime-pinyin-zh-colloq-v1` 加载有用词库 `colloq-hit` 的全集与含词库词句子子集（~137 句）重排 Top-1；
  - `nw-ctrl`（未见过提示符）直接加载相同 `newword-userdb` 提示词的零样本对比；
  - 预测基准 `ime-predict-zh-v1` track A Top-3。

---

## 6. 决策

1. 在 `lex-p15` 与 `lex-p25` 中，选主指标显著高于无提示 `nw-ctrl`（`diff > 0` 且 `p < 0.05`）且通过全部集群守门条件（1、2、3、4a）中主指标更高者；若均未通过，计划结束。
2. 胜出臂须用 `seed = 20261207` 训 `-s2` 并以同样标准通过全部集群守门条件，否则计划结束。
3. `-s2` 通过集群校验后，上传 `nw-ctrl`、胜出臂与 `-s2` 权重做本地 `vime_sim` 守门条件 4b 核验；全部通过后再进入后续 `r2` test 预注册确认与客户端集成评估。

---

## 7. 不在本计划内

- 改动 12,288 词表或增加专用控制 token；
- 修改 Rime C++ 内核打分或重训 200M 教师；
- 读取任何 `test` 或 `blind` 集（含 `r1`/`r2` 及 `newword` test）；
- 日文线。

---

## 偏离

- **阶段 1 建库前修复 `real_hit` 预留评测词隔离（2026-12-07，训练开始前）**：初次在 CPU 集群构建四个 `zh-lex-*-12k` store 后的预览门禁核查中发现，`real_hit` 样本直接从原始语料段落的 `zh_slot` 候选里抽取自然出现词，使得 4 个 store 的 `preview.jsonl` 提示头里分别出现 `2 / 1 / 1 / 0` 个落入 `zh_slot` 10% `eval` 哈希桶的原句词（合成评测人名及 `slot_hit`/`noise_only` 干扰词均为 `0`）。在启动任何模型训练前，已收紧 `DistractorBank.is_heldout` 与 `zh_pinyin_data._lexicon`：`real_hit` 与 `lexicon` 模式下的合成人名均严格过滤 `eval_words` 及 `zh_slot.is_eval(w)`（若整段候选全部属于预留集合，则回退为 `noise_only`），补充了单测断言并删除旧产物后在 CPU 集群从零重编全部四个 `zh-lex-*-12k` store。
