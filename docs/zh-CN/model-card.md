# VimeML模型卡

主要模型卡为[MODEL_CARD.md](../../MODEL_CARD.md)。本页先概述中文模型，随后是日文模型与三语模型。

## 中文模型

| 模型 | 参数量 | 用途 | 发布 |
| --- | ---: | --- | --- |
| vimeml-tiny-zh-v1 | 20,036,736 | 重排 librime（雾凇）拼音候选、联想；Vime 回退模型 | [Voltline/vimeml-tiny-zh-v1](https://huggingface.co/Voltline/vimeml-tiny-zh-v1) |
| vimeml-zh-v3-20m | 17,776,896 | 第三代移动端纯融合 MQA 模型（默认 `s7_b12_g4`，`CONT_ID = 37`）；iPhone/Android（记守门 2b 偏离） | [Voltline/vimeml-zh-v3](https://huggingface.co/Voltline/vimeml-zh-v3) `20m/` |
| vimeml-zh-v2-20m | 20,036,736 | 一个模型完成拼音生成整句、Rime 重排和联想；移动端已由 v3-20m 接替 | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `20m/` |
| vimeml-zh-v2-200m | 193,625,088 | 桌面端（PyTorch）的同样三项任务；公开拼音 test 54.7%，Standard 重排 95.2% | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `200m/` |
| vimeml-zh-v2-800m | 776,524,928 | 桌面端（PyTorch）；公开拼音 test 63.3%，Standard 重排 95.3% | [Voltline/vimeml-zh-v2](https://huggingface.co/Voltline/vimeml-zh-v2) `800m/` |

`vimeml-zh-v3-20m`（`w6_m9_d384_s2`，`tiny_gpt_zh_v3`）采用 9 层、`d_model = d_emb = 384`、6:1 纯融合 MQA（`Q = 6, KV = 1, head_dim = 64`）、SwiGLU `960`、`RoPE`、分头 `QK-norm`、0 层 `ShortConv`（`17,776,896` 参数，`CONT_ID = 37`，默认 `v3_s7_b12_g4`）。2026-12-29 确认（`r2` 第三次打开 + `Standard blind`）通过 `12 / 13` 项（非 `g4` `10 / 10` 全过：`H1a` `cons_s7` `Flip ≥1c` `−1.79` pt `p = 5.00e-05`、`H1b` `s7_b12_g4` `Flip ≥1c` `−0.66` pt `p = 0.0083`、新词 `B` 对 `c40` `+5.35` pt、`Standard blind` full `94.46%` / abbrev `35.27%`）；发布记录守门 2b 偏离（`v3_s7_b12_g4` `beam = 12` 对 `inc-kl-r2` `cons_s7` `beam = 16`：`−1.5287` pt vs `−1.50` pt，`p = 0.0125`）。Mac Core ML `kvbatch-v5` 搜索 `124/125`、Swift 增量 `97.23%`（退格 `20/20`）；iPhone 13 Pro `f150` `122/240`（0 冻结掉点）、`e2e p50/p95 = 63.6/109.0 ms`、稳态 `phys_footprint` `30.17 MiB`（较 `v2` `−51.4%`）。详见[发布范围](zh/release-zh-v3-plan.md)与[确认报告](zh/reports/zh-v3-20m-confirmation-20261229/report.md)。

两个 v1/v2 20M 模型形状相同：12,288 词 SentencePiece Unigram、d384、9 层、6 头、SwiGLU 960、RMSNorm、可学习位置、共享输出头、上下文 128。v1 在 FineWeb2 `cmn_Hani` 与 LCCC 上从随机初始化训练；v2-20m 从 v1 出发，依次经过拼音任务训练、200M 逐 token 蒸馏、口语后训练（`colloq-c40`）、新词复用（`rs-p05`）与全量回放 KL 增量稳定化续训（`inc-kl-r2`，`CONT_ID = 37`）。全量生成用读音词典约束的束搜索（每个键位 16 条），再用模型自身的 LM 分数重排前 10（`gen + 1.6 × lm`）；端侧逐键流式生成采用单分支音节共识滑窗（默认 `cons_s7_cb06`）。

按预注册计划的结果：

- v1：Standard blind 全拼重排 93.8%，Rime 72.3%。
- v2-20m（`inc-kl-r2`，2026-12-22 确认，`r2` 第二次打开对 `rs-p05`）：`colloq-r2` test 在线 `cons_s7` `Flip ≥1c` 由 `26.98%` 降至 `25.32%`（`−1,175`，`p = 5.00e-05`，在线终局 Top-1 `39.19% → 39.94%`）；全量重打分 Top-1 为口语 `r2` `42.42%`、公开 `r2` `54.30%`、新词 `B` `30.73%`（高于 `colloq-c40` `+6.00` pt，`p = 5.00e-05`）；Standard blind 全拼重排 `94.60%`（`1,367/1,445`，对 v1 `+24/−12`，`p = 0.0652`）。更早 `colloq-c40` 的 r1 test 结果为公开集 `51.4%`（线上 v1 路径 `31.0%`）、口语集 `42.3%`（`kd-cont` `39.0%`）。

Core ML 包为 INT8 block32、FP32 计算、CPU_ONLY、iOS 18；`inc-kl-r2` 批量 KV v4 包 `23,271,109` 字节（`.mlmodelc` `22 MB`）。INT8 搜索显示的第一候选与 FP32 fixture 一致 `123/125`（达到 123 门槛），Swift 端逐键增量一致率 `97.74%`（`1,990/2,036`，退格 `10/10`）；iPhone 13 Pro 上 `>150 ms` 列表变化率从 `25%–30%`（简拼）降至 `0.0%`，150 ms 冻结实用口径 Top-1 `49.2% → 51.2%`（`cons_s7_cb06`）。拼音基准只保留三个自动注音器全部一致的句子，读音未经人工审核。模型没有安全微调，Vime 客户端用自己的关键词屏蔽过滤输出。详见 [README.zh-CN.md](../../README.zh-CN.md#中文)、[发布范围](zh/release-zh-v2-plan.md) 与 [确认报告](zh/reports/zh-inc-kl-r2-confirmation-20261222/report.md)。

## 日文模型

公开版本为[V1](https://huggingface.co/Voltline/vimeml-tiny-ja-v1)、[V2.1](https://huggingface.co/Voltline/vimeml-tiny-ja-v2.1)、研究发布[V4.2](https://huggingface.co/Voltline/vimeml-tiny-ja-v4.2)、[vimeml-ja-v6](https://huggingface.co/Voltline/vimeml-ja-v6)（`20m/` 与桌面 `200m/`）及移动端 [vimeml-ja-v7](https://huggingface.co/Voltline/vimeml-ja-v7)（`20m/`）；V2.0、V3 A/B、V4-B、V4.1、V4.3、V5为实验checkpoint。`vimeml-ja-v7-20m`（`jv7_m8_d384_s1-c40`，8L `d=384` `Q=6/KV=1` 纯融合 MQA，`16,326,016` 参数，`kvbatch-v5` / `VML2`）已于 2027-01-01 通过预注册 test 确认（`H1` 对 V4.2 `+16`，`p = 0.0231`；`v6-20m` 守门 kana `−2` / colloq `+1`；`H2` 未通过；0 回退，见[确认报告](ja/reports/ja-v7-20m-confirmation-20270101/report.md)），用于在移动端接替 `vimeml-ja-v6-20m`；桌面端 `200M` 沿用 `Voltline/vimeml-ja-v6`。

### 架构与用途

| 属性 | V1 | V2／V2.1／V3 | V4系列 |
| --- | --- | --- | --- |
| 参数量 | 7,386,624 | 12,537,920 | 15,070,848 |
| 词表／context | 16,384／128 | 16,384／128 | 8,192／128 |
| Hidden／层／头 | 256／4／4 | 320／6／5 | 384／7／6 |
| FFN | GELU，1024 | SwiGLU，832 | SwiGLU，960 |
| 归一化 | Pre-LayerNorm | Pre-RMSNorm，FP32方差 | Pre-RMSNorm |
| 位置／输出 | 可学习位置、共享embedding/head | 可学习位置、共享embedding/head | 可学习位置、共享embedding/head |

各代均为decoder-only因果LM，dropout为0；部署客户端为stateless推理，V2.1与V4.2另有已验证的KV cache研究导出。V4的8K词表保留ID 4–6作转换标记，V4.2未使用且生成时排除。分词器为Unigram、byte fallback，特殊ID为0/1/2/3。V2关闭dummy prefix，词表ID与V1不兼容；联合编码仍可能发生边界重切分。

主要用途是对AzooKey真实候选池按左文重排。context与候选联合分词，以共同token前缀后的logP sum评分；该代理不精确等于字符串条件概率。检索、分词、稳定排序、回退与生成搜索在应用侧实现。短文本续写与下一词联想仍属实验能力，重复与语义错误未消除，未验证通用聊天或事实问答能力。

### 数据与训练

V1/V2冻结语料来自9个FineWeb2-Edu日语分片和Tatoeba，共25,713,003唯一句子，按文档与精确重复分组切分。全面语义近重复与基准污染审计未完成。V1从头训练1轮；V2.0从头4轮；V2.1 restart1从V2.0续训2轮并重建AdamW；extend5携带优化器状态追加3.273轮，部署选定step40000。V2训练有30%合格首窗口prefix crop，验证不裁剪。

V3使用当前8个JpnMix分片的清洗抽样池及两套真人聊天，B另含旧V2语料。聊天为裁剪后有效tokens的5%，包含重复曝光，不等于新增独立语料。A/B未形成稳定替换收益，当时保留V2.1部署。

V4系列使用新的8K词表与固定15.07M架构。V4-B在原V2文本上从头训练；V4.1加入对话与读音条件转换目标；V4.2去掉转换目标，在原文本加约5%对话目标上训练20轮（121亿监督目标），按完整LM验证BPC选择第20轮，选择早于任何IME评分。

V4.3在V4.2方案上增加九个网页分片；V5以V4.3方案训练d512/L8（28,385,792参数，独立的`tiny_gpt_v5`身份）。V5验证BPC降至2.942180，但IME Top-1（Standard 514、Legacy 365、AJIMEE 145、历史dev 124）与V4.2、V4.3无显著差异，二者均不发布、不转换。见[V5训练与结论](ja/training/training-v5.md)。

### 评测与部署边界

V2.1 FP32旧验证BPC为3.0802686，AJIMEE144/200、历史dev122/137、草稿dev1487/2000；INT8对应144、122、1481。Standard development：V2.1／A／B为505／508／507，分母728；已暴露固定reference为535／546／533，分母725；旧500草稿回归为374／368／364。

Standard标签为冻结AI专家审核版，不是母语人工gold。已暴露reference不能用于重新选型或宣称新盲测；旧1000 blind未评分。逐case配对统计未充分校正作者／用户相关性、多重比较与development选型，属于探索性证据。

V4.2：Standard dev 523/728、固定reference 541/725（评分前注册、仅运行一次）、Legacy 370/500、AJIMEE 139/200、历史dev 123/137。reference相对V2.1为+6（改善40、退化34，p=0.56）；Top-1翻转多为同一词的书写形式差异，AJIMEE退化主要是百科领域同音词错误。V4.2与V2.1的准确率差异未达显著：预注册的Standard v2 blind上+22/729（作者簇p=0.0508，未证实），书面语同音词挑战上−12/619（不显著）。V4.2仍为当前部署版本。

V2.1 Core ML包14.33 MB，INT8 block32存储、FP32计算、CPU_ONLY、iOS18以上；输入int32[1,T]、T≤128，输出float32[1,T,16384]原始logits。未压缩转换通过对齐，INT8最大logits误差1.00949144，严格对齐失败。小集命中数相同，但分布和完整排序可能不同；该失败是否为模型规模或架构所固有，尚无结论。

部署的V4.2采用相同INT8配方：包体17.16 MB，输出float32[1,T,8192]；未压缩转换通过（最大误差5.2e-5），INT8严格对齐失败（T=128最大0.477、平均0.0495），各集合Top-1最多变化1条。iPhone 16 Pro Max XCTest宿主中，V4.2 INT8每次predict慢0.16–0.35 ms，重排p95更低（120.9对136.8 ms），峰值footprint低5.6 MB；键盘扩展内存与打字延迟未测量。

短时真机测量不能认证长期内存、功耗或普遍延迟。代码与发布权重采用GPL-3.0-or-later，并依GPLv3第7条附加允许经App Store等应用商店分发的额外许可（见[LICENSE-EXCEPTION](../../LICENSE-EXCEPTION)）；2026-10-22之前的发布采用GPL-2.0-only。源语料和第三方组件保留独立许可。公开发布仅包含聚合报告，不含受限原始基准文本或训练优化器。

## 三语模型

| 模型 | 参数量 | 用途 | 发布 |
| --- | ---: | --- | --- |
| vimeml-multi-v1-1b | 1,041,855,232 | 桌面端（FP32 PyTorch）：中文拼音生成/重排/联想、日文假名生成/重排、英文下一词/前缀补全 | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `1b/` |
| vimeml-multi-v1-200m | 202,670,976 | 桌面端（FP32 PyTorch，1B 蒸馏）：轻量三语伴随版本（含记录在案的中文口语偏差） | [Voltline/vimeml-multi-v1](https://huggingface.co/Voltline/vimeml-multi-v1) `200m/` |

两套发布权重均采用 `Arch2Decoder` 结构（`context_length = 512`、`pack_length = 2048` 窗口隔离因果掩码、Pre-RMSNorm、SwiGLU、RoPE `θ = 10000`、4:1 GQA `head_dim = 64`、逐头 QK-norm、共享词表嵌入与 32,768 词 SentencePiece Unigram 词表）：`1b` 为 `d_model = 2048`、22 层、`d_ff = 5504`；`200m` 为 `d_model = 896`、16 层、`d_ff = 2432`。二者均在清理后的 FineWeb `sample/100BT`、FineWeb-2 `cmn_Hani` 与 `jpn_Jpan`、LCCC-base 及中/日联合读音样本上训练一遍（`163.35B` packed tokens，不包含豆瓣、MMChat 与贴吧对话集）；`200m` 在 CE 终点后再做 `40,000` 步来自 `1b` 的在线 logit 蒸馏（`20.52B` packed tokens）。

按预注册计划、每个 `test` / `blind` 只打开一次的结果（全项 `search_fallbacks = 0`）：

- `vimeml-multi-v1-1b`（`10 / 10` 全通过）：中文公开 `r2` 重排 Top-1 `61.39%`（高于 `zh-v2-20m` `+7.03` pt，`p = 5.00e-5`；仅生成 `51.54%`）、中文口语 `r2` `44.95%`（`+2.59` pt，`p = 0.00135`）、Standard `blind` 全拼 `94.81%`（`zh-v1` `93.77%`）、日文 `kana` 宽松 `89.17%`（高于 `V4.2` `85.00%`，`p = 0.000550`；`ja-v6-20m` `88.00%`）、日文口语宽松 `91.83%`（高于 `ja-v6-20m` `89.50%`，`p = 0.00258`；高于 `ja-v6-200m` `90.00%`，`p = 0.0192`），英文 `ime-en-v1` KSR `67.05%`（Next-Word T1 `23.75%`、Prefix `p2` `66.00%`）。
- `vimeml-multi-v1-200m`（`multi-200m-32k-kd`，通过 `11 / 12` 项检查）：`5 / 5` 蒸馏一致性守门全过（英文 KSR `64.72%` 显著高于 `200m-ce` `63.50%`，`+1.22` pt，`p = 0.0437`）、中文公开 `r2` `57.38%`（`+3.02` pt，`p = 0.00555`）、Standard `blind` `94.60%`、日文 `kana` 宽松 `89.67%`（`+28` 对 `V4.2`，`p = 0.000250`；`+10` 对 `ja-v6-20m`，`p = 0.0463`）、日文口语 `90.33%`；仅在中文口语拼音上低于中文专精后训练的 `vimeml-zh-v2-20m`（`40.51%` 对 `42.36%`，`-1.85` pt，`p = 0.0140`），作为记录在案的跨系列偏离随 `1b/` 一并发布。`multi-1b-48k` 仅保留作研发对照。详见[发布范围](multi/release-multi-v1-plan.md)与[确认报告](multi/reports/multi-v1-confirmation-20261208/report.md)。
