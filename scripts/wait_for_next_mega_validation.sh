#!/bin/bash
# Block until the run's val/stats.json gets a new line (a new validation point),
# or the tmux session ends. Usage: wait_for_next_mega_validation.sh <val_stats_json> <tmux_session>
F="$1"; S="$2"
N=$( [ -f "$F" ] && wc -l < "$F" || echo 0 )
while tmux has-session -t "$S" 2>/dev/null; do
  M=$( [ -f "$F" ] && wc -l < "$F" || echo 0 )
  [ "$M" -gt "$N" ] && { echo "new validation point ($M total)"; exit 0; }
  sleep 30
done
echo "tmux session $S ended"
