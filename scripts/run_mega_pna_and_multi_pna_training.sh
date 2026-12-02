#!/bin/bash
# TR@CE: train MEGA-PNA (main model) or Multi-PNA (side benchmark) on AMLworld HI-Small
# with the official, unmodified MEGA code (github.com/hcagri/MEGA-GNN-TMLR, MIT licence;
# commit in setup/mega_gnn_official_repo_commit_used.txt). All our settings are passed
# as command-line overrides, never by editing that repo.
#
# Usage (run inside tmux, one run at a time):
#   ./run_mega_pna_and_multi_pna_training.sh <mega_pna|multi_pna> <seed> <epochs>
#   e.g. ./run_mega_pna_and_multi_pna_training.sh mega_pna 1 100
#
# Writes:
#   log:     ~/trace-fyp/logs/<model>_seed<S>_<E>_epochs.log  (every line timestamped)
#   results: ~/MEGA-GNN-TMLR/results_<model>_seed<S>_<E>_epochs/<config>/<seed>/
#            (copy into the repo with save_mega_run_progress.sh)
#
# Batch settings are PER MODEL:
#   mega_pna:  batch 4096 x accumulation 8, 512 iterations/epoch. Deviation: paper config
#              is 8192 x 4 x 256, which runs out of GPU memory under WSL; ours keeps the
#              same 32,768 tx per update and ~2.1M tx per epoch.
#   multi_pna: the paper config's own 2048 x 4, 256 iterations/epoch (8,192 tx per
#              update, ~0.5M tx per epoch). Fits in memory, so no deviation. (Fixed 2 Dec:
#              the first Multi-PNA attempt wrongly used MEGA's settings.)
# Other deviations (report them): epoch budget <E> (paper 400) plus our early-stop rule
#   (scripts/summarise_mega_validation_progress.py); 6 data-loader workers (speed only).
set -euo pipefail

MODEL="${1:?model: mega_pna or multi_pna}"
SEED="${2:?seed}"
EPOCHS="${3:?epochs}"
NUM_WORKERS="${NUM_WORKERS:-6}"

case "$MODEL" in
  mega_pna)  CFG=configs/PNA/AML-Small-HI-MEGA-PNA.yaml;  BATCH=4096; ACCUM=8; ITERS=512 ;;
  multi_pna) CFG=configs/PNA/AML-Small-HI-Multi-PNA.yaml; BATCH=2048; ACCUM=4; ITERS=256 ;;
  *) echo "unknown model: $MODEL (use mega_pna or multi_pna)"; exit 1 ;;
esac

RUN="${MODEL}_seed${SEED}_${EPOCHS}_epochs"
LOG="$HOME/trace-fyp/logs/${RUN}.log"
OUT_DIR="$HOME/MEGA-GNN-TMLR/results_${RUN}"   # must be absolute: the repo doubles relative paths

# conda's activate scripts use unset variables (e.g. QT_XCB_GL_INTEGRATION), so
# relax "set -u" just for activation.
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate megagnn
set -u
cd "$HOME/MEGA-GNN-TMLR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less GPU memory fragmentation

{
  echo "START $(date '+%F %T') | $RUN | cfg $CFG | batch $BATCH x accum $ACCUM, $ITERS iters/epoch | workers $NUM_WORKERS"
  python -u -m MegaGNN.main --cfg "$CFG" \
    dataset.dir "$HOME/data" \
    out_dir "$OUT_DIR" \
    wandb.use False \
    seed "$SEED" \
    optim.max_epoch "$EPOCHS" \
    train.batch_size "$BATCH" \
    optim.batch_accumulation "$ACCUM" \
    train.iter_per_epoch "$ITERS" \
    num_workers "$NUM_WORKERS" 2>&1
  echo "END $(date '+%F %T')"
} | while IFS= read -r line; do echo "$(date '+%F %T') $line"; done | tee "$LOG"
