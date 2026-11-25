#!/bin/bash
# Block until something worth reporting happens in a MEGA / Multi-PNA run:
#   - a new validation point in val/stats.json (then wait 2 min so the test score and
#     best checkpoint are written too);
#   - the tmux session ends (finished or crashed);
#   - ALERT: the training log has not changed for 30 min (hang);
#   - ALERT: "nan" appears in a loss in the training log.
# Usage: wait_for_next_mega_validation.sh <val_stats_json> <tmux_session> <training_log>
F="$1"; S="$2"; LOG="$3"
HANG_SECONDS=1800
N=$( [ -f "$F" ] && wc -l < "$F" || echo 0 )
while tmux has-session -t "$S" 2>/dev/null; do
  M=$( [ -f "$F" ] && wc -l < "$F" || echo 0 )
  if [ "$M" -gt "$N" ]; then
    sleep 120
    echo "new validation point ($M total)"; exit 0
  fi
  if grep -qiE "'loss': (nan|inf)" "$LOG" 2>/dev/null; then
    echo "ALERT: NaN/inf loss in $LOG"; exit 0
  fi
  AGE=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ "$AGE" -gt "$HANG_SECONDS" ]; then
    echo "ALERT: $LOG unchanged for $((AGE / 60)) min (possible hang)"; exit 0
  fi
  sleep 30
done
echo "tmux session $S ended"
