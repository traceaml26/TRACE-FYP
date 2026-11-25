#!/bin/bash
# Runs alongside a MEGA / Multi-PNA training run (in its own tmux session) and, without
# any human or Claude in the loop:
#   - saves + pushes progress at every new validation point (save_mega_run_progress.sh);
#   - applies the early-stop rule: if validation_progress.md says "EARLY_STOP: yes",
#     sends Ctrl-C to the training session (the best checkpoint is already on disk);
#   - does a final save + push when the training session ends for any reason.
# Usage: autosave_and_early_stop_mega_run.sh <run_name> <mega_out_dir> <config_name> <seed> <training_tmux_session>
set -uo pipefail
RUN="$1"; OUT="$2"; CFG="$3"; SEED="$4"; SESSION="$5"
S="$HOME/trace-fyp/scripts"
VAL="$OUT/$CFG/$SEED/val/stats.json"
LOG="$HOME/trace-fyp/logs/${RUN}.log"
PROGRESS="$HOME/trace-fyp/results/$RUN/validation_progress.md"
EVENTS="$HOME/trace-fyp/logs/${RUN}_autosave_events.log"
note () { echo "$(date '+%F %T') $*" | tee -a "$EVENTS"; }

note "autosave started for $RUN (training session $SESSION)"
while tmux has-session -t "$SESSION" 2>/dev/null; do
  EVENT=$("$S/wait_for_next_mega_validation.sh" "$VAL" "$SESSION" "$LOG")
  note "$EVENT"
  "$S/save_mega_run_progress.sh" "$RUN" "$OUT" "$CFG" "$SEED" >/dev/null 2>&1 \
    && note "saved + pushed" || note "save had an error (see git status)"
  if grep -q "EARLY_STOP: yes" "$PROGRESS" 2>/dev/null; then
    note "early-stop rule fired: $(grep 'EARLY_STOP' "$PROGRESS")"
    tmux send-keys -t "$SESSION" C-c
    for _ in $(seq 60); do tmux has-session -t "$SESSION" 2>/dev/null || break; sleep 5; done
    tmux kill-session -t "$SESSION" 2>/dev/null
    echo "$(date '+%F %T') STOPPED BY EARLY-STOP RULE" >> "$LOG"
    break
  fi
  case "$EVENT" in ALERT*) note "alert raised, continuing to watch";; esac
done
"$S/save_mega_run_progress.sh" "$RUN" "$OUT" "$CFG" "$SEED" >/dev/null 2>&1
note "final save + push done; autosave exiting"
