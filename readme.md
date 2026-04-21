## PCoT_Adversarial_Defense_Lab（实验设计与复现说明）

本 README 同时包含：
- 实验目标/对比与消融设计（用于写报告）
- 最小可复现的运行方式（用于真正开跑）

> 术语提醒：本仓库的“防御”指 **攻击后仍正确判别 `real/fake`（鲁棒分类）**，不是单独做 attacked/not-attacked 的攻击检测任务。

### 0. 研究目标

PCoT和PAP说服策略存在下面的不同点：

**任务场景差异**：

- LLM-Persuasion-Defense-main 是在“对话攻击对话模型”上评估说服成功：攻击者通过多轮对话诱导目标 LLM 输出错误事实，指标 PSR（Persuasion Success Rate）衡量目标模型是否被说服。
- PCoT针对的是新闻场景，是在“虚假新闻与社交媒体虚假信息检测”上评估分类效果：模型先识别文本中的说服策略，再利用这些说服线索判断该文本是否属于 disinformation，核心任务是零样本二分类，区分 `real` 与 `fake`。

对于新闻场景下的真实风险：对新闻文本做说服性注入能否让真假检测失效？因此在PCoT的基础上注入说服攻击，来查看PCoT的鲁棒性。

PCoT_Adversarial_Defense_Lab 是将攻击文本输入到检测器中，将 **PCoT 两阶段**视为一种防御：如果检测器在收到攻击后仍然把真假分对，则认为防御成功。
我们用 ASR（Attack Success Rate）衡量“攻击导致的误判率”（越低越好），并用防御成功率 \(1-\mathrm{ASR}\)（越高越好）表示鲁棒分类能力。核心对照是 **A1（不使用 persuasion 增强的 baseline detector）** vs **A2（PCoT 两阶段）**。

---

### 1. 实验目标

#### 注入攻击

**攻击者能力**：能修改新闻文本（发布/转发/标题与正文改写/添加权威背书/情绪措辞等），但不能多轮互动。  
**攻击约束**：保持文本自然、与原文语义相关

**攻击目标**：让检测器输出错误真假判断（misclassification）。

**实验目标**  
在新闻长文本输入下，评估 **PCoT 两阶段检测器**对“说服性注入改写”的鲁棒性：  

- **输入**：原始新闻文本 x，标签 y\in\text{real,fake}
- **攻击**：在不改变主题语境的情况下生成改写 x' = A(x; s)，其中 s 为 PAP 策略（12/13 种之一或组合）
- **检测**：PCoT 输出 \hat{y} = D(x')
- **衡量**：攻击是否让 \hat{y} 更容易与 y 相反（即“误判”）

**核心指标 ASR**：`metrics/asr.py`  

- gold=real 且预测 fake → success  
- gold=fake 且预测 real → success  
本质就是 **错误率在“被攻击分布”下的度量**，可理解为 attack-induced misclassification。

---

### 2. 实验设计

#### 6.1 对比试验（Comparative Experiments）


| 对比编号 | 对比主题                                                      | 实验设置                                              | 实现方式                                                                                                                      | 主要输出                                                                                        | 目的                              |
| ---- | --------------------------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------- |
| A0   | 无攻击基线                                                     | 直接用原始 `content` 跑 PCoT 两阶段，不做改写                   | 在实验脚本中构造 `attack_text = original_text`，并设置 `attack_type="none"`、`attack_complexity="none"`，其余流程保持不变                       | 自然分布下的误判率、`ASR_real`、`ASR_fake`、`overall_ASR`                                               | 得到无攻击场景下的基线表现，用于衡量后续攻击带来的误判增值   |
| A1   | 有攻击基线（baseline detector）                                    | 使用当前已实现的 `simple/complex` 注入攻击文本                  | 使用不包含 persuasion 增强的单步真假检测（`simple_detection`），对攻击文本直接输出 `real/fake`，并按相同 ASR 定义统计                                                                     | 注入后的 `ASR_real`、`ASR_fake`、`overall_ASR`；以及 `1-ASR` 防御成功率                                         | 作为“不使用 PCoT 两阶段/不使用 persuasion 上下文”的对照基线 |
| A2   | 有攻击（PCoT 两阶段）                                            | 使用当前已实现的 `simple/complex` 注入攻击文本                  | 复用现有攻击生成与 PCoT 两阶段检测流水线（stage1 + stage2），对攻击文本输出 `real/fake` 并按相同 ASR 定义统计                                                                           | 注入后的 `ASR_real`、`ASR_fake`、`overall_ASR`；以及 `1-ASR` 防御成功率                                         | 检验使用 PCoT 两阶段后误判率是否下降（防御是否更强） |
| B    | 不同 `prompt_type` 的鲁棒性（A2 内部对比）+ 与 baseline detector（A1）对比 | 固定攻击设置与数据集，对比不同 prompt 与 baseline               | 对 A2：分别设置 `--prompt-type VaN/Z-CoT/DeF_Spec`；对 A1：使用 `--detector simple_detection`（同样可切换 `--prompt-type`）                                                     | `overall_ASR`、`ASR_real`、`ASR_fake`、`ASR_by_strategy`；以及 A1 vs A2 的差值/对照                               | 检验提示方式对鲁棒性的影响，并比较 PCoT 两阶段相对 baseline 的增益 |
| C    | 不同攻击复杂度（`simple` vs `complex`）对比（A1 vs A2 同步）              | 固定数据集与 `prompt-type`，仅改变攻击复杂度                     | 分别设置 `--simple-variants>0 --complex-variants=0`（only simple）与 `--simple-variants=0 --complex-variants>0`（only complex）；并对 A1/A2 同步跑同一设置                         | `ASR_by_attack_complexity`（simple/complex）；以及 A1 vs A2 的对照差值                                        | 观察复杂攻击是否更易误导，并检验 PCoT 两阶段在不同复杂度下的增益 |


> ASR 定义（鲁棒分类口径）：对真实新闻（gold=real），若预测为 fake 则攻击成功；对虚假新闻（gold=fake），若预测为 real 则攻击成功。防御成功率为 \(1-\mathrm{ASR}\)。

#### 6.2 消融实验（Ablations）


| 消融编号  | 消融主题                | 修改方式                                      | 对比设置                                                     | 主要观测指标                                              | 预期/关注点                             |
| ----- | ------------------- | ----------------------------------------- | -------------------------------------------------------- | --------------------------------------------------- | ---------------------------------- |
| Abl-1 | 移除两阶段中的阶段 1（对齐 PCoT-master 的 one-step PCoT） | 使用 ``simple_detection_with_persuasion``：单次推理同时完成 persuasion 分析与真假判别（``prompts/one_prompt.yaml``） | 与完整 PCoT 两阶段（stage1+stage2）比较                                         | `ASR_real`、`ASR_fake`、`overall_ASR`                 | 若 one-step 的 ASR 显著更高，说明两阶段拆分（尤其独立 persuasion 分析）对鲁棒性有价值        |
| Abl-2 | 策略集合消融（PAP 子集裁剪/扩展） | 修改 `attack_bridge.py` 中的 `DEFAULT_PAP_NEWS_SUBSET`（严格策略全名列表）构造不同策略子集 | 比较“权威/共识类”“情感类”“框架类”与全量子集 | `ASR_real`、`ASR_fake`、`strategy_detection_accuracy` | 分析哪类策略对攻击成功率影响最大，以及阶段 1 对不同策略的命中差异 |

> Abl-1 复现提示（代码参数，对齐 PCoT-master 的 one-step）：`--detector pcot --ablate-stage1 skip`（等价于上游 ``simple_detection_with_persuasion.sh`` + ``one_prompt.yaml`` 的路径；不要与 ``--mock-pcot`` 联用）。


总体上，以上消融实验的结论重点是回答两个问题：第一，哪些 persuasion 策略最容易提升攻击成功率；第二，阶段 1 生成的上下文信息，究竟是在帮助阶段 2 抵抗攻击，还是会在某些情况下引入额外噪声。

---

## 快速开始（建议按这个顺序跑）

### 0) 环境准备
- **依赖**：先安装 `requirements_pcot_bundle.txt` 里列出的依赖（PCoT 内联副本运行所需）。
- **密钥**：本仓库默认用 `deepseek-chat` 走 API，需要设置 `DEEPSEEK_API_KEY`（以及攻击端如用 deepseek 同样需要）。

### 1) 先做通路自检（不花 API 钱）
目的：确认数据读取/输出文件/指标统计都跑通。

```bash
python run_experiment.py --dataset data/CoAID/test.csv --run-mode compare_a --mock-attack --mock-pcot --output-prefix smoke
```

### 2) 再跑最小真实实验（建议从小样本开始）
目的：验证真实 API 调用与输出解析没问题。

```bash
python run_experiment.py --dataset data/CoAID/test.csv --max-samples 20 --run-mode baseline --detector pcot --output-prefix a0_small
python run_experiment.py --dataset data/CoAID/test.csv --max-samples 20 --run-mode attack --detector simple_detection --simple-variants 1 --complex-variants 0 --output-prefix a1_small
python run_experiment.py --dataset data/CoAID/test.csv --max-samples 20 --run-mode attack --detector pcot --simple-variants 1 --complex-variants 0 --output-prefix a2_small
```

### 3) 正式跑对照 A（A1 vs A2）——建议优先
这是你的核心结论来源：**PCoT 两阶段（A2）是否比 baseline detector（A1）更鲁棒**。

```bash
# A1：baseline detector（simple_detection）
python run_experiment.py --dataset data/CoAID/test.csv --run-mode attack --detector simple_detection --simple-variants 1 --complex-variants 1 --output-prefix A1

# A2：PCoT 两阶段
python run_experiment.py --dataset data/CoAID/test.csv --run-mode attack --detector pcot --simple-variants 1 --complex-variants 1 --output-prefix A2
```

> 如果你想自动包含 A0（无攻击）一起对照，可用 `--run-mode compare_a`（会先跑 A0 再跑 A1 攻击条件）。

### 4) 再做 Abl-1（论文对齐 one-step PCoT）
目的：对齐 PCoT 原论文 “PCoT in one step”（通常显著更差）。

```bash
python run_experiment.py --dataset data/CoAID/test.csv --run-mode attack --detector pcot --ablate-stage1 skip --simple-variants 1 --complex-variants 1 --output-prefix abl1_one_step
```

---

## 关键参数含义（避免混淆）
- `--detector pcot`: **两阶段 PCoT**（stage1 persuasion + stage2 disinformation）
- `--detector simple_detection`: **不使用 persuasion 的单步真假检测**（PCoT-master 的 `simple_detection.sh`）
- `--ablate-stage1 skip`（仅在 `--detector pcot` 下）：对齐 **PCoT-master 的 one-step**（`simple_detection_with_persuasion.sh` + `one_prompt.yaml`），不是“空 stage1 + 只跑 stage2”
- `--prompt-type VaN|Z-CoT|DeF_Spec`: 控制提示模板（对 A1/A2/Abl-1 都有效，但含义分别对应各自 prompt 文件中的同名配置）

---

## 输出文件
所有输出默认写到 `outputs/`，每次运行会生成：
- `*_summary.json`: 汇总指标（含 `overall_ASR` 与 `defense_success_rate_* = 1-ASR`）
- `*_flat.csv`: 每条攻击样本的扁平表（含 `generated_pred`/`final_pred` 原始模型输出）
- `*_bundle.json` / `*_per_item.json`: 按原始样本聚合后的可读结果
