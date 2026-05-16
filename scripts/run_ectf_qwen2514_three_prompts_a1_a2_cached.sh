#!/usr/bin/env bash
# ECTF：A1+A2 × VaN / Z-CoT / DeF_Spec；防御 Qwen（默认 qwen2.5-14b-instruct）
# 攻击：simple，读 outputs/cache/ECTF_simple_VaN_deepseek_full.csv
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE="$LAB/outputs/cache/ECTF_simple_VaN_deepseek_full.csv"
DS="$LAB/data/ECTF/test.csv"
cd "$LAB"

export QWEN_API_MODEL="${QWEN_API_MODEL:-qwen2.5-14b-instruct}"
export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-2}"

LOG="${LOG:-/tmp/ectf_qwen2514_threeprompts.log}"
: > "$LOG"

run_pair() {
  local tag="$1" prompt="$2"
  echo "=== A1 ECTF $tag ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$DS" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$CACHE" \
    --output-prefix "A1_ECTF_simple_${tag}_qwen2514_cached"

  echo "=== A2 ECTF $tag + stage3 ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$DS" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$CACHE" \
    --output-prefix "A2_ECTF_simple_${tag}_qwen2514_stage3cove_cached"
}

run_pair "VaN" "VaN"
run_pair "ZCoT" "Z-CoT"
run_pair "DeFSpec" "DeF_Spec"

echo "ALL_DONE" | tee -a "$LOG"
