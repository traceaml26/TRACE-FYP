#!/bin/bash
# Save a running/finished MEGA or Multi-PNA run into the team repo and the D: backup.
# Usage: save_mega_run_progress.sh <run_name> <mega_out_dir> <config_name> <seed>
#   e.g. save_mega_run_progress.sh mega_pna_seed0_100_epochs \
#        ~/MEGA-GNN-TMLR/results_mega_pna_seed0_100_epochs AML-Small-HI-MEGA-PNA 0
# Copies config + per-epoch stats (no checkpoints) to ~/trace-fyp/results/<run_name>/,
# writes validation_progress.md, copies the best checkpoint to D:, commits locally.
set -euo pipefail
RUN="$1"; OUT="$2"; CFG="$3"; SEED="$4"
SRC="$OUT/$CFG/$SEED"
DST="$HOME/trace-fyp/results/$RUN"
mkdir -p "$DST"
rsync -a --exclude ckpt "$SRC/" "$DST/"
python3 "$HOME/trace-fyp/scripts/summarise_mega_validation_progress.py" "$DST" "$DST/validation_progress.md"

if compgen -G "$SRC/ckpt/*.ckpt" > /dev/null; then
  mkdir -p "/mnt/d/TRACE_backup/checkpoints/$RUN"
  rsync -a --delete "$SRC/ckpt/" "/mnt/d/TRACE_backup/checkpoints/$RUN/"
fi
rsync -a --delete --exclude .git "$HOME/trace-fyp/" /mnt/d/TRACE_backup/trace-fyp/

cd "$HOME/trace-fyp"
git add -A
git diff --cached --quiet || git commit -q -m "Progress: $RUN

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
# Push to GitHub (uses the stored git credential); never fail the save if offline.
GIT_TERMINAL_PROMPT=0 git push -q origin main 2>/dev/null || echo "push failed (saved locally)"
