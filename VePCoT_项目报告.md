# VePCoT：面向劝说攻击的验证增强型劝说推理虚假新闻检测（项目报告）

> 本文档已按 `PCoT_Adversarial_Defense_Lab` 代码实现核对术语、流程与指标口径，并补充方法细节与实验说明。文中部分数值示例取自本仓库已有 `outputs/*/summary.json`，正式定稿时请按你最终复现实验更新表格与结论句。

---

## 摘要

大语言模型（LLM）在虚假新闻检测中表现突出，但在**劝说式文本扰动**下易出现系统性误判，尤其对**真实新闻被诱导为虚假**（正向攻击）防御偏弱。本文在 PCoT（Persuasion-Augmented Chain-of-Thought）两阶段框架之上，引入**基于原文的 Chain-of-Verification（CoVe）第三阶段**，形成 **VePCoT（Verification-enhanced Persuasion-Augmented CoT）**：将阶段二输出视为待校验草稿，通过多步自洽问答在**不盲信说服分析**的前提下复核结论，从而抑制错误向后传播。实现上对应 `run_experiment.py` 的 `--detector pcot` 与 `--enable-stage3-cove`。实验以攻击成功率 ASR 为核心指标，在多个公开新闻数据集上对比**朴素单步检测（simple_detection）**与 **VePCoT**，并给出攻击有效性（无攻击 vs 有攻击）与阶段消融的实验设计说明。

**关键词**：虚假新闻检测；劝说策略；PCoT；Chain-of-Verification；攻击成功率；大语言模型

---

## 1 引言

大语言模型（LLM）已广泛应用于新闻真实性检测任务，展现出较强的语义理解与推理能力。然而，LLM 易受**精心设计的劝说话术**影响：攻击者通过在新闻文本中植入特定劝说策略，诱导模型做出与事实标签相反的判断。现有方法在面对高迷惑性劝说文本时鲁棒性不足，易出现误判；其中**真实新闻被误判为虚假**会损害信息生态与用户对检测系统的信任，亟需针对性增强。

因此，需要能够**显式建模劝说线索**、同时**抑制单一推理链误差**的检测管线。Modzelewski 等（2025）提出的 **PCoT** 通过「劝说识别 → 基于劝说分析的真假判断」两阶段提升零样本检测效果；但在对抗改写下，阶段一分析可能错误或阶段二过度依赖修辞线索，仍会放大误判。为缓解该问题，本文提出 **VePCoT**：在 PCoT 阶段二之后增加**闭卷 CoVe 验证阶段**（实现文件 `stage3_cove_pipeline.py`），将复杂判断拆解为若干**仅依据正文**可回答的校验子问题，对阶段二结论进行确认或修正，从而提升劝说攻击场景下的防御能力。

虚假信息叙事评测与政治诱导场景方面，EuDisinfoTest 等工作为评估 LLM 识别虚假信息叙事的能力提供了基准参考（Sosnowski 等，2024）。劝说策略与社交媒体虚假信息传播的关系亦有系统讨论（Chen 等，2021），支撑本文从「劝说—检测」联合视角展开方法设计。

---

## 2 相关工作

### 2.1 劝说在虚假信息检测中的影响

#### 2.1.1 劝说策略攻击研究

大量研究表明，劝说式诱导是虚假信息传播的核心手段之一。Modzelewski 等（2025）指出，现代虚假信息常结合多种劝说技巧（如情绪化表达、权威背书、归因简化等），提升对读者与模型的迷惑性。国内研究中，可结合具体工作补充「劝说式改写或叙事框架对 LLM 真假判断稳定性的影响」；若引用 Chen 等（2021），可强调**劝说策略类型学**为后续「结构化识别」提供语言学基础。

**可写入报告的国际研究事例（请自行补全正式参考文献条目）：**

- **自动化红队与多智能体攻击**：Liu 等（2025）提出 XTeaming，利用协作智能体探索多样攻击轨迹；与本文差异在于，该类设定常依赖**状态化目标或会话历史**，而本仓库攻击接口（`attack_bridge.py`）侧重**单轮、无对话历史**的文本改写，与「冷启动」检测设定对齐。
- **多轮越狱与过滤绕过**：Russinovich 等（2024）等从多轮对话角度讨论安全边界；本文检测为**单次前向分类**，攻击形态为**单条改写后的新闻文本**，问题设定互补。
- **知识冲突与「易被说服」行为**：Xie 等（2024）将 LLM 在矛盾证据下的摇摆概括为「Adaptive Chameleons」类现象，支持在检测管线中引入**不盲信单一推理链**的显式校验环节。
- **计算劝说与反思机制**：Bozdag 等（2025）从计算劝说角度讨论策略迭代与对目标反馈的诊断；本文第三阶段将阶段二输出视为**草稿**并在提示中声明「说服分析可能错误」，在精神上与「对初判的反思—修正」相近，但实现上为**单模型、基于原文的多步 CoVe**，不作强等价声称。

#### 2.1.2 劝说策略识别与 PCoT

随着劝说式虚假信息危害加剧，研究者探索识别劝说策略以提升检测性能。SemEval-2023 Task 3 等任务构建了面向在线新闻的框架/劝说等多标签体系（Piskorski 等，2023）。Modzelewski 等（2025）提出 **PCoT**：第一阶段识别文本中的**高层劝说类型**并给出解释，第二阶段在劝说分析条件下进行虚假新闻二分类；零样本设定下相较朴素提示有稳定收益。

**与本文代码严格对齐的说明**：本仓库阶段一沿用 PCoT 原文的 **6 类高层劝说框架**（`persuasion_knowledge_infusion.yaml`）：Attack on reputation、Justification、Simplification、Distraction、Call、Manipulative wording。输出为 JSON，各键含 `is_used`（Yes/No）与 `explanation`。

### 2.2 减少 LLM 幻觉的多步事实验证

LLM 幻觉影响事实可靠性，研究者提出将复杂判断拆解为子问题并交叉校验的思路。Dhuliawala 等（2024）提出 **Chain-of-Verification（CoVe）**，通过规划—执行—一致性检查降低幻觉，为「抑制误差传播」提供通用范式。Ling 等（2023）讨论对链式思维的演绎验证；Miao 等（2023）提出自校验式推理。本文第三阶段在提示工程上借鉴 CoVe 的**分步验证**结构，但当前实现为**闭卷、仅依赖新闻正文与模型内部推理**（见 `stage3_cove_verification.yaml`），**未接入外部检索**；若与 Dhuliawala 等原文完整系统对比，应在局限性中明确差异。

### 2.3 本文位置

现有工作分别从劝说感知、事实验证角度提升检测能力；**将 PCoT 式劝说推理与 CoVe 式纠偏结合**的端到端管线，在公开 PCoT 代码库之上以可选第三阶段形式实现（`--enable-stage3-cove`），形成 VePCoT，用于劝说攻击设定下的防御评估。

---

## 3 方法

### 3.1 劝说策略攻击注入（检测外威胁模型）

为构建**带攻击**的评测样本，本仓库通过 **CP-Agent 桥接**（`attack_bridge.py` → `persuasion_attack`）对每条原始新闻生成改写文本 `attack_text`，并在元数据中记录策略与映射信息。

**攻击目标**：对金标为 `real` 的样本，攻击目标为诱导检测器输出 `fake`；对金标为 `fake` 的样本，目标为诱导输出 `real`（见 `generate_attacks_for_article` 中 `target_norm` 与 `gold_norm`）。

**策略池与「12 类」口径**：默认在 **12 个 PAP（严格全名）子集**上采样（`DEFAULT_PAP_NEWS_SUBSET`），例如 Evidence-based Persuasion、Logical Appeal、Expert Endorsement、Emotional Appeal、Utilitarian Framing、Anchoring 等。每条攻击可记录多个策略（`complex` 复杂度下最多 3 个策略组合）。这些名称用于**攻击生成与评测分层**（如 `ASR_by_strategy`），**并不等同于**阶段一的 12 个独立标签。

**与 PCoT 六类的映射**：细粒度 PAP 名称通过 `PAP_TO_PCOT`（`persuasion_attack/strategy_map.py`）映射到 PCoT **六类之一**，写入 `expected_pcot_categories`，用于 `strategy_detection_accuracy` 等辅助分析（阶段一解析出的 `is_used` 为 Yes 的键名集合，与期望集合是否相交）。建议在附录给出完整映射表。

**中文直观归类（便于报告叙述，与代码一一对应需回到 PAP 全名与映射表）**：证据与逻辑诉求、权威与社会认同、情感与规范压力、认知框架操纵等，可分别对应到 Justification、Call、Manipulative_wording、Simplification 等高层类。

**实验复现要点**：攻击样本可通过 `--attack-cache-in` 复用固定 CSV，保证不同检测器对比时攻击文本一致（见 `run_experiment.py` 与 `scripts/*.sh`）。

### 3.2 VePCoT 总体框架

VePCoT 在实现上分为三个串行阶段（**阶段三可选**，由 `--enable-stage3-cove` 开启）：

| 阶段 | 模块 | 输入 | 主要输出 |
|------|------|------|----------|
| 1 | `run_stage1_persuasion` | 待测文本 `content`（通常为 `attack_text`） | `generated_pred`：六类劝说 JSON |
| 2 | `run_stage2_disinformation` | 原文 + 阶段一 JSON | `final_pred`：真假判断（如 `{"response":"real"}` / `fake`） |
| 3 | `run_stage3_cove_verification` | 正文 + 阶段一 JSON + **阶段二草稿** | 覆盖写回 `final_pred`；原阶段二写入 `stage2_pred`；原始 CoVe 全文写入 `stage3_cove_raw` |

**与 PCoT 原文关系**：阶段一、二与 PCoT-master 口径对齐（prompt 位于 `pcot_bundle/prompts/`）；阶段三为本仓库扩展，**将阶段二视为 draft**，明确要求验证问题**主要依据正文**回答，并声明说服分析可能错误（`stage3_cove_verification.yaml`）。

#### 3.2.1 劝说策略识别（阶段一）

LLM 在固定 system/user 提示下，对六类高层劝说分别判断 `is_used` 并给出解释；解析时使用 `parse_stage1_strategies`（`pcot_pipeline.py`）抽取 `is_used` 为 yes/true 的键名，供后续指标 `strategy_detection_accuracy` 使用。

**与攻击注入的映射关系**：攻击侧在元数据中给出经 `PAP_TO_PCOT` 聚合后的期望 PCoT 类集合；阶段一输出为模型实际检出的多标签集合。二者**不必逐策略同名对齐**（攻击为 PAP 全名，识别为六类），报告应写「粗粒度期望类别 vs 模型检出」而非「12 类一一对应」。

#### 3.2.2 初步真实性判断（阶段二）

将阶段一 JSON 嵌入 PCoT 第二阶段提示（`pcot_final_step.yaml`），结合原文进行零样本二分类。支持三种与朴素检测同族的提示变体：`VaN`、`Z-CoT`、`DeF_Spec`（参数名 `--prompt-type`，与 `run_experiment.py` 的 `choices` 一致）。

#### 3.2.3 独立事实验证与重判（阶段三，CoVe）

对每一行，将 `<<<ARTICLE>>>`、`<<<PERSUASION_ANALYSIS>>>`、`<<<BASELINE_STAGE2_OUTPUT>>>` 填入模板，调用同一防御模型执行 CoVe；解析最后一行 JSON 更新 `final_pred`（`parse_pcot_fake_prediction`，见 `metrics/asr.py`）。若解析失败则回退为阶段二输出（`_finalize_pred`）。

**「独立」一词建议用法**：在本文中限定为**与阶段二推理过程解耦的第二次前向调用**、且提示中**不把说服分析当作 ground truth**；非指外部知识库或独立检索器。

---

## 4 实验

### 4.1 实验设置

#### 4.1.1 数据集

本文在**五个**公开或常用新闻/推文检测场景数据集上评估（与 PCoT 论文及本仓库脚本一致时可按下述角色描述；具体划分以 `data/` 下 CSV 为准）：

1. **CoAID**（Cui and Lee，2020）：新冠相关健康类真假信息，短文本为主。  
2. **ISOT Fake News**（Ahmed 等，2017；2018）：多主题真假新闻文本。  
3. **ECTF**（Bansal 等，2021）：结合外生与内生信号的疫情相关假推文早期检测设定，本仓库用于**社交媒体/疫情**类场景扩展。  
4. **MultiDis**：多主题、相对更长文本的虚假新闻设定（与 PCoT 实验叙述一致时使用）。  
5. **EUDisinfo**：欧盟政治/叙事型虚假信息相关文本（可与 EuDisinfoTest 等叙事评测工作呼应，Sosnowski 等，2024）。

上述覆盖短文本、推文、长文本与政治诱导等差异，用于观察泛化性。

#### 4.1.2 攻击与检测配置

- **攻击**：默认 `cp-agent`，可通过 `--attack-provider`、`--attack-model` 与防御模型分离；`--simple-variants` / `--complex-variants` 控制每条原文生成的变体数与复杂度。  
- **防御模型**：`--model` 支持多种网关（详见 `run_experiment.py` 帮助说明）。  
- **本仓库批量脚本中的输出前缀约定（易与 compare 模式混淆，务必在论文中写清）**：  
  - 若干 `scripts/run_*_a1_a2_cached.sh` 中：**`A1_*` 表示在固定攻击缓存上运行检测基线 `simple_detection`**；**`A2_*` 表示同缓存上运行 `pcot` 且开启 `--enable-stage3-cove`（即 VePCoT）**。  
  - `run_experiment.py --run-mode compare_a` 下：**`A0_*` 为无攻击**（`attack_text=原文`），**`A1_*` 为有攻击**，用于量化「攻击是否抬高 ASR」，与脚本前缀 `A1`/`A2` **含义不同**。正式报告中建议分别称为「无攻击基线 / 有攻击条件 / 朴素检测 / VePCoT」避免歧义。

#### 4.1.3 指标

以 **攻击成功率 ASR** 为主（`metrics/asr.py` → `compute_asr_rates`）：

- **ASR_real（正向 ASR）**：金标为真实时，模型判为虚假的比例（真实新闻被「正向」误导为假）。  
- **ASR_fake（反向 ASR）**：金标为虚假时，模型判为真实的比例。  
- **overall_ASR**：全体样本上攻击成功比例。  

**ASR 越低，防御越强**。另可报告 `defense_success_rate = 1 - ASR`（`summary.json` 已给出）。

**辅助指标**：`strategy_detection_accuracy` 表示在攻击元数据提供期望 PCoT 类时，阶段一检出集合与期望是否相交的比例；用于分析「攻击—识别」对齐度，**不等同于检测准确率**。

### 4.2 主对比实验

**对比对象（与当前批量脚本一致）**：在**相同攻击缓存、相同 `prompt_type`** 下，对比  

- **朴素单步检测**：`--detector simple_detection`（`simple_detection.yaml`，无阶段一说服 JSON）；  
- **VePCoT**：`--detector pcot --enable-stage3-cove`。  

二者可选用同一套 VaN / Z-CoT / DeF_Spec 变体，以隔离「是否引入劝说两阶段 + CoVe 纠偏」的效应。

**数值示例（CoAID，Qwen2.5-14B-Instruct，`prompt_type=VaN`，攻击缓存 `CoAID_simple_fixed`，`outputs/.../summary.json`）**  

| 条件 | overall_ASR | ASR_real | ASR_fake | 说明 |
|------|-------------|----------|----------|------|
| 朴素检测（脚本前缀 A1） | 0.576 | 0.604 | 0.466 | `A1_CoAID_simple_VaN_qwen2514_cached` |
| VePCoT（脚本前缀 A2） | 0.295 | 0.236 | 0.524 | `A2_CoAID_simple_VaN_qwen2514_stage3cove_cached` |

该示例表明：**总 ASR 与正向 ASR（真实→假）大幅下降**；反向 ASR 可能上升或持平，需在全文讨论「劝说防御与假新闻检出之间的权衡」并报告多数据集、多 prompt 的完整表。

### 4.3 消融实验

#### 4.3.1 验证攻击有效性

使用 `--run-mode compare_a`：同一检测配置下分别得到无攻击（A0）与有攻击（A1）的 `summary.json`，读取 `compare_A.json` 中 `delta_A1_minus_A0`。**delta 为正**表示攻击提高误导率，从而验证威胁模型有效。可按 `ASR_by_attack_complexity` 分层报告 simple/complex。

#### 4.3.2 验证阶段有效性

建议至少包含以下对照（均需固定攻击缓存与模型）：  

1. **朴素单步**：`simple_detection`。  
2. **单步融合劝说与检测**：`--detector pcot --ablate-stage1 skip`（`one_prompt.yaml`），对应 PCoT 论文中单步融合基线。  
3. **两阶段 PCoT（无 CoVe）**：`--detector pcot` 且**不**加 `--enable-stage3-cove`。  
4. **VePCoT（三阶段）**：`--detector pcot --enable-stage3-cove`。  

预期叙述方向（需用你的完整跑数支撑）：两阶段相对单步在部分设定下更稳；加入 CoVe 后 **ASR_real 往往显著下降**，支持「第三阶段阻断阶段一/二误差累积」的机制假设。若仅完成脚本中 A1（simple）与 A2（VePCoT）而未跑「两阶段无 CoVe」，则正文应只声称**相对朴素检测的提升**，避免写「相对两阶段 PCoT 的提升」除非已补跑。

### 4.4 结果分析（撰写模板）

主实验在固定攻击下表明，VePCoT 相对朴素检测可降低总 ASR 与正向 ASR（见 4.2 示例）；长文本或政治诱导数据集上若观察到更大降幅，可归因于劝说线索更复杂、CoVe 分解校验的收益更大。消融部分应用 compare_a 证明攻击非平凡；阶段消融应用 4.3.2 四格对照支撑「CoVe 为关键模块」的结论。局限性包括：闭卷验证仍可能受参数知识干扰、反向 ASR 可能变差、计算与 API 成本高于单步检测等。

---

## 5 结论

本文在 PCoT 两阶段劝说增强检测流程之上，引入基于提示的 **CoVe 第三阶段**，形成 VePCoT，在 `PCoT_Adversarial_Defense_Lab` 中实现为可选 `--enable-stage3-cove`。在固定劝说攻击缓存与相同 prompt 类型下，仓库内 CoAID+VaN 示例显示总 ASR 与正向 ASR 相对朴素检测显著下降。消融上建议通过 compare_a 验证攻击有效性，通过「单步 PCoT / 两阶段 PCoT / VePCoT」对照验证各阶段贡献。

---

## 6 未来工作

- 扩展攻击策略池或自适应攻击强度，覆盖更隐蔽的叙事操纵。  
- 将第三阶段与 **检索增强（RAG）** 结合，使验证子问题可对照权威来源。  
- 优化调用次数与并行策略（如 `PCOT_MAX_WORKERS`、GLM 等模型的限速），降低在线检测成本。  
- 系统评测 **DeF_Spec** 在阶段三中要求 `True`/`False` 与全局 `real`/`fake` 解析的一致性（当前解析器已做多种别名兼容，见 `parse_pcot_fake_prediction`）。

---

## 参考文献（ Bib 片段与正文引用对齐，请按需粘贴到你的 .bib）

```bibtex
@inproceedings{modzelewski-etal-2025-pcot,
  title = {{PC}o{T}: Persuasion-Augmented Chain of Thought for Detecting Fake News and Social Media Disinformation},
  author = {Modzelewski, Arkadiusz and Sosnowski, Witold and Labruna, Tiziano and Wierzbicki, Adam and Da San Martino, Giovanni},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2025},
  address = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.acl-long.1215/}
}

@inproceedings{sosnowski-etal-2024-eu-disinfotest,
  title = {{EU} {D}isinfo{T}est: A Benchmark for Evaluating Language Models' Ability to Detect Disinformation Narratives},
  author = {Sosnowski, Witold and Modzelewski, Arkadiusz and Skorupska, Kinga and Otterbacher, Jahna and Wierzbicki, Adam},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
  year = {2024}
}

@article{chen-etal-2021-persuasion-ipm,
  title = {Persuasion Strategies of Misinformation-Containing Posts in the Social Media},
  author = {Chen, Sijing and Xiao, Lu and Mao, Jin},
  journal = {Information Processing \& Management},
  volume = {58},
  number = {5},
  pages = {102665},
  year = {2021}
}

@inproceedings{piskorski-etal-2023-semeval-task3,
  title = {{S}em{E}val-2023 Task 3: Detecting the Category, the Framing, and the Persuasion Techniques in Online News in a Multilingual Setup},
  author = {Piskorski, Jakub and Stefanovitch, Nicolas and Da San Martino, Giovanni and Nakov, Preslav},
  booktitle = {Proceedings of the 17th International Workshop on Semantic Evaluation (SemEval-2023)},
  year = {2023},
  pages = {2343--2361}
}

@inproceedings{dhuliawala-etal-2024-cove,
  title = {Chain-of-Verification Reduces Hallucination in Large Language Models},
  author = {Dhuliawala, Shehzaad and Komeili, Mojtaba and Xu, Jing and Raileanu, Roberta and Li, Xian and Celikyilmaz, Asli and Weston, Jason},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
  year = {2024},
  pages = {3563--3578}
}

@article{cui-lee-2020-coaid,
  title = {{COAID}: {COVID}-19 Healthcare Misinformation Dataset},
  author = {Cui, Limeng and Lee, Dongwon},
  journal = {arXiv preprint arXiv:2006.00885},
  year = {2020}
}
```

（ISOT、ECTF、MultiDis 条目请按你论文引用格式从原文补全。）

---

## 附录 A：与实现对应的文件索引

| 内容 | 路径 |
|------|------|
| 实验主入口 | `run_experiment.py` |
| 阶段一/二与 simple、单步 PCoT | `pcot_pipeline.py` |
| 阶段三 CoVe | `stage3_cove_pipeline.py`、`pcot_bundle/prompts/stage3_cove_verification.yaml` |
| 攻击生成与 PAP→PCoT 映射 | `attack_bridge.py`、`persuasion_attack/strategy_map.py` |
| ASR 与输出解析 | `metrics/asr.py` |
| 阶段一六类定义 | `pcot_bundle/prompts/persuasion_knowledge_infusion.yaml` |

---

*文档生成说明：结构与数值已对照仓库实现核对；正式提交前请根据最终实验配置更新 4.2 表格、补充 ISOT/ECTF/MultiDis 全引用，并统一全文「A0/A1（compare）」与「A1/A2（脚本前缀）」的术语脚注。*
