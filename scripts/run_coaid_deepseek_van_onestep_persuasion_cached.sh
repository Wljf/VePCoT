#!/usr/bin/env bash
# CoAID：DeepSeek-Chat + VaN + PCoT 单步融合（simple_detection_with_persuasion）
# 攻击：读 outputs/cache/CoAID_simple_fixed.csv（与 A1_CoAID_simple_VaN_deepseek_cached 相同）
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE="$LAB/outputs/cache/CoAID_simple_fixed.csv"
DS="$LAB/data/CoAID/test.csv"
cd "$LAB"

export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-1}"
LOG="${LOG:-/tmp/coaid_deepseek_van_onestep_persuasion.log}"

: > "$LOG"
echo "=== CoAID | deepseek-chat | VaN | one-step persuasion+detection | cache=$CACHE ===" | tee -a "$LOG"
python run_experiment.py \
  --dataset "$DS" --content-col content --label-col label \
  --model deepseek-chat --prompt-type VaN \
  --detector pcot --ablate-stage1 skip \
  --simple-variants 1 --complex-variants 0 --max-samples 0 \
  --attack-cache-in "$CACHE" \
  --output-prefix Abl1_CoAID_simple_VaN_deepseek_onestep_cached \
  2>&1 | tee -a "$LOG"

echo "ALL_DONE" | tee -a "$LOG"
