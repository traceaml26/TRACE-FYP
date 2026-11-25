#!/bin/bash
# Save a running/finished MEGA or Multi-PNA run into the team repo and the D: backup.
# Usage: save_mega_run_progress.sh <run_name> <mega_out_dir> <config_name> <seed>
#   e.g. save_mega_run_progress.sh mega_pna_seed0_100_epochs \
#        ~/MEGA-GNN-TMLR/results_mega_pna_seed0_100_epochs AML-Small-HI-MEGA-PNA 0
# Copies config + per-epoch stats to ~/trace-fyp/results/<run_name>/, the current
# best-validation checkpoint to results/<run_name>/best_model_checkpoint/, writes
# validation_progress.md, backs up to D: (if present), commits and pushes to GitHub.
set -euo pipefail
RUN="$1"; OUT="$2"; CFG="$3"; SEED="$4"
SRC="$OUT/$CFG/$SEED"
DST="$HOME/trace-fyp/results/$RUN"
mkdir -p "$DST"
rsync -a --exclude ckpt --exclude best_model_checkpoint "$SRC/" "$DST/"
python3 "$HOME/trace-fyp/scripts/summarise_mega_validation_progress.py" "$DST" "$DST/validation_progress.md"

# Best-validation checkpoint (~1 MB) also goes into the repo, so GitHub has the weights.
if compgen -G "$SRC/ckpt/*.ckpt" > /dev/null; then
  mkdir -p "$DST/best_model_checkpoint"
  rsync -a --delete "$SRC/ckpt/" "$DST/best_model_checkpoint/"
fi

# D: backup only on a PC that has it (the second lab PC may not).
BACKUP=/mnt/d/TRACE_backup
if [ -d "$BACKUP" ]; then
  if compgen -G "$SRC/ckpt/*.ckpt" > /dev/null; then
    mkdir -p "$BACKUP/checkpoints/$RUN"
    rsync -a --delete "$SRC/ckpt/" "$BACKUP/checkpoints/$RUN/"
  fi
  rsync -a --exclude .git "$HOME/trace-fyp/" "$BACKUP/trace-fyp/"
else
  echo "no $BACKUP on this PC: skipping D: backup (checkpoint stays in $SRC/ckpt)"
fi

cd "$HOME/trace-fyp"
git add -A
git diff --cached --quiet || git commit -q -m "Progress: $RUN

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
# Push to GitHub (uses the stored git credential); never fail the save if offline.
# Pull first: two lab PCs push to the same repo (each run writes only its own files,
# so the rebase is clean).
export GIT_TERMINAL_PROMPT=0
{ git pull -q --rebase origin main && git push -q origin main; } 2>/dev/null \
  || echo "push failed (saved locally)"
