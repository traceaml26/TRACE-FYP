#!/bin/bash
# TR@CE: E1 runs on AMLworld HI-Small with the official MEGA code
# (github.com/hcagri/MEGA-GNN-TMLR, MIT licence).
# Run from inside the MEGA-GNN-TMLR folder after setup.
#
# Usage:
#   DATA_DIR=/path/to/data OUT_DIR=./results ./run_mega_pna_and_multi_pna_training.sh

set -euo pipefail

DATA_DIR="$(realpath -m "${DATA_DIR:-$HOME/data}")"     # holds AML/Small-HI/raw/HI-Small_Trans.csv
OUT_DIR="$(realpath -m "${OUT_DIR:-./results}")"   # must be absolute: the repo doubles relative paths
mkdir -p "$OUT_DIR" logs

# Fixed seeds, so every run can be repeated exactly (the repo's run.sh picks
# random seeds, which we avoid for reproducibility).
MEGA_SEEDS=(0 1 2)        # main model: 3 seeds now, add 3 and 4 for the paper
MULTI_SEEDS=(0)           # side benchmark: 1 seed now, 3 for the paper

run () {
  local cfg="$1" seed="$2" tag="$3"
  echo "=== $tag | seed $seed | $(date) ==="
  python -m MegaGNN.main --cfg "$cfg" \
    seed "$seed" \
    dataset.dir "$DATA_DIR" \
    out_dir "$OUT_DIR/$tag" \
    wandb.use False \
    2>&1 | tee "logs/${tag}_seed${seed}.log"
}

# Main model: MEGA-PNA
for s in "${MEGA_SEEDS[@]}"; do
  run configs/PNA/AML-Small-HI-MEGA-PNA.yaml "$s" mega_pna_hi_small
done

# Side benchmark: Multi-PNA+EU (same repo, ports on, no multi-edge grouping)
for s in "${MULTI_SEEDS[@]}"; do
  run configs/PNA/AML-Small-HI-Multi-PNA.yaml "$s" multi_pna_hi_small
done

echo "All runs done: $(date)"
