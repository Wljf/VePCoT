#!/usr/bin/env bash
# CoAID 全量测试集：A1（simple_detection + VaN）+ A2（pcot + VaN + stage3），防御模型 Qwen，攻击读缓存。
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE="$LAB/outputs/cache/CoAID_simple_fixed.csv"
DS="$LAB/data/CoAID/test.csv"
cd "$LAB"
# DashScope/Qwen 并发过高易 429，串行更稳（可用环境变量覆盖）
export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-1}"

LOG="${LOG:-/tmp/coaid_qwen_van_a1_a2.log}"
: > "$LOG"

echo "=== A1 CoAID Qwen VaN (simple_detection) ===" | tee -a "$LOG"
python run_experiment.py \
  --dataset "$DS" --content-col content --label-col label \
  --model Qwen --prompt-type VaN --detector simple_detection \
  --simple-variants 1 --complex-variants 0 --max-samples 0 \
  --attack-cache-in "$CACHE" \
  --output-prefix A1_CoAID_simple_VaN_qwen_cached

echo "=== A2 CoAID Qwen VaN + stage3 ===" | tee -a "$LOG"
python run_experiment.py \
  --dataset "$DS" --content-col content --label-col label \
  --model Qwen --prompt-type VaN --detector pcot \
  --simple-variants 1 --complex-variants 0 --max-samples 0 \
  --attack-provider deepseek --enable-stage3-cove \
  --attack-cache-in "$CACHE" \
  --output-prefix A2_CoAID_simple_VaN_qwen_stage3cove_cached

echo "ALL_DONE" | tee -a "$LOG"
