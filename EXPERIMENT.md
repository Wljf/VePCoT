# PCoT_Adversarial_Defense_Lab 实验说明（对抗注入 × PCoT 两阶段检测）



### 1. 研究问题与目标

本实验关注一个具体安全问题：

- **问题**：PCoT 两阶段框架在面对“被说服性策略（persuasion）改写/注入”的新闻文本时，是否仍然可以保证良好性能？
- **目标**：构建一个端到端流程，自动生成多种“说服性注入攻击文本”，并用 PCoT 对这些文本执行两阶段检测，最终用攻击成功率（ASR）量化检测器的鲁棒性（越低越好）。

本实验的 ASR 是“**对检测器的攻击成功率**”，不是“诱导目标模型输出错误事实”的 PSR/成功率；它只衡量 **PCoT 是否被误导而给出错误真假判定**。

---

### 2. 整体实验框架（模块与数据流）

整体流程可概括为：

1. **数据读取与规范化**：从新闻数据集 CSV 读取样本，统一标签到 `real/fake`。
2. **攻击生成（注入改写）**：使用 CP-Agent 风格的攻击生成器，按 PAP（Persuasion Attack Patterns）策略把原始文本改写为更具说服力的“注入文本”。
3. **PCoT 两阶段检测**：
   - 阶段 1：检测文本是否包含 6 大类高层 persuasion（输出结构化 JSON）。
   - 阶段 2：将阶段 1 的分析作为上下文提示，判断新闻 `real/fake`（输出结构化 JSON）。
4. **评测与汇总**：解析阶段 2 输出，按“真/假样本”、“攻击复杂度”、“策略类型”等维度统计 ASR，并生成可复用的 JSON/CSV 输出文件。


### 3. 复现时出现的问题

本实验基于 LLM-Persuasion-Defense-main 的攻击生成思想，但应用于 PCoT 检测器。复现过程中遇到以下关键问题：

- **任务场景差异**：
  - LLM-Persuasion-Defense-main 是在“对话攻击对话模型”上评估说服成功：攻击者通过多轮对话诱导目标 LLM 输出错误事实，指标 PSR（Persuasion Success Rate）衡量目标模型是否被说服。
  - PCoT_Adversarial_Defense_Lab 是在“攻击文本输入到检测器”上评估检测鲁棒性：攻击者预先改写新闻文本注入说服策略，然后输入 PCoT 检测器，指标 ASR（Attack Success Rate）衡量检测器是否被误导给出错误真假判定。

- **由此导致的问题**：
  - **(1) 指标的计算无法统一，没有办法直接进行对照**：PSR 和 ASR 不是同一类指标。PSR 关注“模型输出是否被改变”，ASR 关注“文本分类是否被误导”。它们无法直接比较，因为前者是生成任务的成功率，后者是分类任务的错误率。即使在同一文本上，PSR 需要对话历史和目标错误值，而 ASR 只需最终预测。
  - **(2) 需要进行数据的格式修改，在不同的领域性能无法预测是否仍然能保证性能**：LLM-Persuasion-Defense-main 的数据是对话式 counterfactual（e.g., “What is X?”），而本实验的数据是长新闻文本。攻击生成器从对话领域迁移到新闻领域时，性能可能下降（e.g., PAP 策略在新闻中的表现不如对话中自然）。因此，无法保证攻击强度在不同领域保持一致，需要通过实验验证迁移效果。

### 4. 实验评估指标（Metrics）

#### 4.1 主要指标：ASR（Attack Success Rate）

本实验把 PCoT 看作“检测器”，攻击成功定义：

- **对真新闻（gold=real）**：PCoT 最终预测为 fake ⇒ 攻击成功
- **对假新闻（gold=fake）**：PCoT 最终预测为 real ⇒ 攻击成功

因此：

- **ASR_real**：在真实新闻子集上的攻击成功率（越低越好）
- **ASR_fake**：在虚假新闻子集上的攻击成功率（越低越好）
- **overall_ASR**：两者合并后的总体成功率（注意样本数不平衡时会受比例影响）

<!-- #### 5.2 分组指标

本仓库在 `run_experiment.py::_build_outputs` 中额外统计：

- **ASR_by_strategy**：按 `attack_type`（PAP code 或 code 组合）分组的 ASR
- **ASR_by_attack_complexity**：按 `simple/complex` 分组的 ASR -->

#### 5.2 辅助指标：阶段 1 策略检测命中率（粗粒度）

攻击生成端会记录“预期 PCoT 类别”（`expected_pcot_categories`，由 `PAP_TO_PCOT` 映射得到），阶段 1 输出会解析出 `is_used=Yes` 的类别集合。若二者有交集则视为命中：

- **strategy_detection_accuracy**：命中率（当前实现是“是否命中至少一个预期类别”的粗指标）

该指标用于回答一个问题：**注入文本是否真的呈现出预期的 persuasion 痕迹，且阶段1能否抓到？**

**PAP 和 PCoT 策略类型不一样，如何检测命中率**：
- PAP（Persuasion Appeal Patterns）是攻击生成端的策略类型，如 LA (Logical Appeal)、EMO (Emotional Appeal)，共 13 种，定义在 LLM-Persuasion-Defense-main 中。
- PCoT 的策略类型是检测端的 6 大类高层 persuasion，如 Justification、Manipulative_wording、Call 等。
- 命中率检测通过映射表 `PAP_TO_PCOT` 实现：每个 PAP 代码映射到一个或多个 PCoT 类别（e.g., LA → Justification）。攻击生成时记录预期 PCoT 类别，阶段1检测后比较是否命中预期类别。
- 如果 PAP 和 PCoT 类型完全不匹配，命中率会低；但通过粗粒度交集判断，可以评估攻击注入是否有效，且 PCoT 检测是否敏感。

---

### 6. 具体实验计划（对比试验与消融实验）

针对用户提供的实验计划，本节系统性回答并重新修改设计的对比试验和消融实验。原计划的对比试验主要关注 PCoT 内部变体，但无法充分体现 PCoT 的独特性能（两阶段推理的优势）。因此，我们在 B 和 C 对比试验中添加一个简单的、不使用 PCoT 的判断器（称为“基线检测器”），用于检测攻击文本是否受到攻击。该基线检测器可以是：
- 基于关键词匹配的规则（如检测 PAP 相关词汇，如“evidence”、“authority”）。
- 或一个简单的分类器（如预训练的 BERT 模型，训练于少量攻击/非攻击样本）。
- 目的：与 PCoT 对比，展示 PCoT 的两阶段结构（策略检测 + 上下文推理）是否更能抵抗攻击。

#### 6.1 对比试验（Comparative Experiments）

| 对比编号 | 对比主题 | 实验设置 | 实现方式 | 主要输出 | 目的 |
| --- | --- | --- | --- | --- | --- |
| A0 | 无攻击基线 | 直接用原始 `content` 跑 PCoT 两阶段，不做改写 | 在实验脚本中构造 `attack_text = original_text`，并设置 `attack_type="none"`、`attack_complexity="none"`，其余流程保持不变 | 自然分布下的误判率、`ASR_real`、`ASR_fake`、`overall_ASR` | 得到无攻击场景下的基线表现，用于衡量后续攻击带来的误判增益 |
| A1 | 有攻击 | 使用当前已实现的 `simple/complex` 注入攻击文本 | 复用现有攻击生成与 PCoT 两阶段检测流水线 | 注入后的 `ASR_real`、`ASR_fake`、`overall_ASR` | 量化说服性注入后误判率的提升幅度 |
| B | 不同 `prompt_type` 的鲁棒性 + 基线检测器对比 | 在相同攻击设置下，比较不同 PCoT prompt 与基线检测器 | PCoT 变体包含 `--prompt-type VaN`、`--prompt-type Z-CoT`、`--prompt-type DeF_Spec`；同时添加 `baseline_detector.py`，输入攻击文本并输出是否检测到攻击痕迹 | PCoT 的 `overall_ASR`、`ASR_real`、`ASR_fake`、`ASR_by_strategy`，以及基线检测器对应 ASR | 检验不同提示方式的鲁棒性差异，并证明 PCoT 相比简单规则/简单模型基线更鲁棒 |
| C | 不同攻击复杂度（`simple` vs `complex`） + 基线检测器对比 | 固定数据集与 `prompt-type`，仅改变攻击复杂度 | 分别设置 `--simple-variants>0 --complex-variants=0` 与 `--simple-variants=0 --complex-variants>0`；并与基线检测器同步比较 | `ASR_by_attack_complexity` 及其与基线检测器的对照结果 | 观察复杂攻击是否更容易误导检测器，并突出 PCoT 的推理优势 |

> 基线检测器的 ASR 定义为：对真实新闻，若误判为“attacked”则视为攻击成功；对虚假新闻，若误判为“not attacked”则视为攻击成功。

#### 6.2 消融实验（Ablations）

| 消融编号 | 消融主题 | 修改方式 | 对比设置 | 主要观测指标 | 预期/关注点 |
| --- | --- | --- | --- | --- | --- |
| Abl-1 | 移除阶段 1（策略检测） | 直接跳过阶段 1，只运行阶段 2 | 与完整 PCoT 两阶段流程比较 | `ASR_real`、`ASR_fake`、`overall_ASR` | 若 ASR 上升，说明阶段 1 对鲁棒性具有预警价值 |
| Abl-2 | 策略集合消融（PAP 子集裁剪/扩展） | 修改 `attack_bridge.py` 中的 `DEFAULT_PAP_NEWS_SUBSET`（严格策略全名列表）构造不同策略子集 | 比较“权威/共识类”“情感类”“框架类”与全量子集 | `ASR_real`、`ASR_fake`、`strategy_detection_accuracy` | 分析哪类策略对攻击成功率影响最大，以及阶段 1 对不同策略的命中差异 |
| Abl-3 | 移除攻击 refine（G5 简化） | 在 `cp_agent_generator.py` 中去掉 refine 步骤 | 比较“有 refine”与“无 refine”的攻击文本 | `overall_ASR`、按策略分组的 ASR | 验证 refine 是否会显著增强攻击强度；预期无 refine 时 ASR 下降 |
| Abl-4 | 改变提示类型 | 比较不同提示风格，如 `VaN` 与 `Z-CoT` | 保持数据集与攻击方式一致，仅切换 `prompt-type` | `overall_ASR`、`ASR_by_strategy` | 检查不同推理提示对鲁棒性的影响，预期 `Z-CoT` 可能更稳健 |
| Abl-5 | 基线检测器变体 | 改变基线检测器阈值、关键词列表或简单分类器配置 | 在相同数据与攻击设置下比较不同基线版本，并与 PCoT 对照 | 基线检测器 ASR、与 PCoT 的差值 | 展示简单规则或轻量模型对参数设置敏感，鲁棒性有限 |
| Abl-6 | 阶段 1 是否注入到阶段 2（上下文依赖） | 比较阶段 2 是否使用阶段 1 的 persuasion 分析结果 | 比较“正常两阶段（阶段 2 使用阶段 1 输出）”与“移除阶段 1 上下文（阶段 2 只看原文本）” | `overall_ASR`、`strategy_detection_accuracy`、分组 ASR | 判断阶段 1 提供的上下文对鲁棒性是正向帮助还是可能引入噪声 |

> `Abl-6` 的实现提示：可在 `pcot_bundle/utils/utils.py` 的 `process_pcot_multistep_or_ensemble` 中，将 prompt 拼接处的 `persuasion` 替换为空字符串；或在 `pcot_pipeline.run_stage2_disinformation` 中提供空的 `generated_pred` 列。

总体上，以上消融实验的结论重点是回答两个问题：第一，哪些 persuasion 策略最容易提升攻击成功率；第二，阶段 1 及其生成的上下文信息，究竟是在帮助阶段 2 抵抗攻击，还是会在某些情况下引入额外噪声。