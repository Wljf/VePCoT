# VePCoT Adversarial Defense Lab

在虚假新闻检测场景下，用 **PAP 说服策略注入** 攻击文本，评估 **PCoT 两阶段检测器**（及 Stage-3 Chain-of-Verification）相对单步 baseline 的鲁棒性。核心指标为 **ASR**（攻击导致的误判率，越低越好）。

本仓库仅支持三类防御模型与两类攻击后端：

| 角色 | CLI 取值 | 环境变量 |
|------|----------|----------|
| 防御 DeepSeek | `--model deepseek-chat` | `DEEPSEEK_API_KEY` |
| 防御 Qwen | `--model Qwen` | `QWEN_API_KEY` 或 `DASHSCOPE_API_KEY`；可选 `QWEN_API_MODEL` |
| 防御豆包 Seed | `--model Doubao-Seed-1.6-flash`（别名 `Doubao`） | `ARK_API_KEY`；可选 `DOUBAO_API_MODEL` |
| 攻击 DeepSeek | `--attack-provider deepseek`（默认） | `DEEPSEEK_API_KEY` |
| 攻击 Qwen | `--attack-provider qwen` | `QWEN_API_KEY` / `DASHSCOPE_API_KEY` |

论文 LaTeX 见 `doc/paper_acl/vepcot_acl.tex`；图表生成脚本见 `scripts/`。

---

## 目录结构

```
PCoT_Adversarial_Defense_Lab/
├── run_experiment.py          # 主入口
├── pcot_pipeline.py           # PCoT stage1 + stage2
├── stage3_cove_pipeline.py    # Stage-3 CoVe（可选）
├── attack_bridge.py           # CP-Agent 攻击桥接
├── model_registry.py          # 模型别名校验
├── metrics/                   # ASR 等指标
├── pcot_bundle/               # PCoT 内联副本（prompts + utils）
├── persuasion_attack/         # 攻击侧 CP-Agent 接口
├── data/                      # 数据集 CSV
├── outputs/                   # 实验结果与攻击缓存
└── scripts/                   # 批量实验与论文表格脚本
```

---

## 安装

```bash
cd PCoT_Adversarial_Defense_Lab
pip install -r requirements_pcot_bundle.txt
cp .env.example .env   # 填入 API 密钥
```

---

## 实验条件

| 条件 | 说明 | 典型 CLI |
|------|------|----------|
| **A0** | 无攻击基线 | `--run-mode baseline` |
| **A1** | 有攻击 + 单步检测（无 PCoT 两阶段） | `--detector simple_detection` |
| **A2** | 有攻击 + PCoT 两阶段 | `--detector pcot` |
| **A2+S3** | A2 + Stage-3 CoVe | `--detector pcot --enable-stage3-cove` |
| **Abl-1** | 单步 PCoT（对齐 PCoT-master one-step） | `--detector pcot --ablate-stage1 skip` |

`--prompt-type` 可选 `VaN` / `Z-CoT` / `DeF_Spec`。

---

## 快速开始

### 1. 干跑（不调用 API）

```bash
python run_experiment.py \
  --dataset data/CoAID/test.csv \
  --run-mode compare_a \
  --mock-attack --mock-pcot \
  --output-prefix smoke
```

### 2. 小样本真实跑通

```bash
python run_experiment.py \
  --dataset data/CoAID/test.csv --max-samples 20 \
  --model deepseek-chat --run-mode attack \
  --detector pcot --prompt-type VaN \
  --simple-variants 1 --output-prefix a2_small
```

### 3. 使用攻击缓存（推荐正式实验）

先生成或复用 `outputs/cache/*.csv`，再跑 A1/A2：

```bash
python run_experiment.py \
  --dataset data/CoAID/test.csv \
  --model deepseek-chat --prompt-type DeF_Spec \
  --detector pcot --enable-stage3-cove \
  --attack-cache-in outputs/cache/CoAID_simple_fixed.csv \
  --output-prefix A2_CoAID_DeFSpec_deepseek_stage3
```

---

## 批量脚本（`scripts/`）

| 脚本 | 模型 |
|------|------|
| `run_defspec_a1_a2_all_cached.sh` | DeepSeek，五数据集 DeF_Spec A1/A2+S3 |
| `run_zcot_a1_a2_all_cached.sh` | DeepSeek，Z-CoT |
| `run_coaid_deepseek_van_onestep_persuasion_cached.sh` | DeepSeek，Abl-1 one-step |
| `run_coaid_qwen2514_three_prompts_a1_a2_cached.sh` | Qwen 2.5-14B，CoAID 三 prompt |
| `run_ectf_qwen2514_three_prompts_a1_a2_cached.sh` | Qwen，ECTF |
| `run_eudisinfo_isot_multidis_qwen2514_three_prompts_a1_a2_cached.sh` | Qwen，EUDisinfo/ISOT/MultiDis |
| `run_doubao16flash_coaid_ectf_three_prompts_a1_a2_cached.sh` | 豆包 Seed 1.6-flash |
| `run_doubao16flash_eudisinfo_isot_three_prompts_a1_a2_cached.sh` | 豆包 |
| `run_doubao16flash_multidis_three_prompts_a1_a2_cached.sh` | 豆包 |
| `generate_main_comparison_table.py` | 汇总 `outputs/` → `doc/tables/` |
| `generate_strategy_heatmap_deepseek_van.py` | 策略热力图 |

---

## 输出

每次运行在 `outputs/<prefix>/` 生成：

- `summary.json` — `overall_ASR`、`ASR_real`、`ASR_fake` 等
- `flat.csv` — 逐条攻击样本与模型原始输出
- `bundle.json` / `per_item.json` — 按原文聚合的可读结果
- `artifacts/` — 中间 CSV（stage1/stage2/stage3 等）

---

## 主要参数

```
--dataset PATH          数据集 CSV
--model MODEL           deepseek-chat | Qwen | Doubao-Seed-1.6-flash
--detector pcot|simple_detection
--prompt-type VaN|Z-CoT|DeF_Spec
--attack-provider deepseek|qwen
--attack-cache-in PATH  跳过攻击生成，直接读缓存
--enable-stage3-cove    启用 Stage-3 CoVe（仅 pcot 两阶段）
--ablate-stage1 skip    单步 PCoT（Abl-1）
--mock-attack / --mock-pcot   干跑
```

---

## 引用

若使用本代码，请同时引用 PCoT 原论文及本仓库 `doc/paper_acl/` 中的 VePCoT 文稿。
