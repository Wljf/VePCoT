#!/usr/bin/env bash
# 等待 CoAID+ECTF 豆包任务结束，再启动 EUDisinfo+ISOTFakeNews
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
WAIT_LOG="${WAIT_LOG:-/tmp/doubao16flash_coaid_ectf_threeprompts.log}"
NOHUP_LOG="${NOHUP_LOG:-/tmp/doubao16flash_coaid_ectf.nohup.log}"
WATCH_LOG="${WATCH_LOG:-/tmp/doubao_watch_coaid_ectf_then_eudisinfo_isot.log}"

: > "$WATCH_LOG"
echo "[watch] $(date -Is) waiting for CoAID+ECTF ALL_DONE in $WAIT_LOG or $NOHUP_LOG" | tee -a "$WATCH_LOG"

while true; do
  if grep -q "ALL_DONE" "$WAIT_LOG" 2>/dev/null || grep -q "ALL_DONE" "$NOHUP_LOG" 2>/dev/null; then
    echo "[watch] $(date -Is) CoAID+ECTF finished." | tee -a "$WATCH_LOG"
    break
  fi
  # 若主脚本进程已不存在且日志无 ALL_DONE，也检查是否异常退出
  if ! pgrep -f "run_doubao16flash_coaid_ectf_three_prompts_a1_a2_cached.sh" >/dev/null 2>&1; then
    if grep -q "ALL_DONE" "$WAIT_LOG" 2>/dev/null || grep -q "ALL_DONE" "$NOHUP_LOG" 2>/dev/null; then
      break
    fi
    echo "[watch] $(date -Is) WARNING: coaid_ectf script not running and no ALL_DONE yet; keep waiting 60s..." | tee -a "$WATCH_LOG"
  fi
  sleep 60
done

echo "[watch] $(date -Is) starting EUDisinfo + ISOTFakeNews ..." | tee -a "$WATCH_LOG"
cd "$LAB"
exec bash scripts/run_doubao16flash_eudisinfo_isot_three_prompts_a1_a2_cached.sh
