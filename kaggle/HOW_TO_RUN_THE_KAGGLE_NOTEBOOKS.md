# Kaggle runs: how to run them

Plan (26 Nov): HI-Small seeds stay on the lab PC; LI-Small runs on Kaggle, all of its seeds on
one GPU type (T4; Kaggle no longer offers P100 here). Both use the official MEGA code at the same commit, unmodified.

Edit `build_kaggle_notebooks.py`, then regenerate: `python kaggle/build_kaggle_notebooks.py`.

## Step 1: build the data cache (CPU, uses no GPU quota)

Notebook: `kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li.ipynb`

1. Kaggle → Create → Notebook → File → Import notebook → this file.
2. Settings: Accelerator **None**, Internet **On**.
3. Add Input: dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`.
4. Save Version → **Save & Run All**.

Output: MEGA's processed cache for Small-HI and Small-LI + `mega_processed_cache_manifest.json`
(row counts, laundering counts, file hashes, package versions).

## Step 2: seed 0 recheck + LI-Small speed test (GPU)

Notebook: `kaggle_gpu_mega_pna_seed0_recheck_and_li_small_speed_test.ipynb`

1. Upload `results/mega_pna_seed0_100_epochs/best_model_checkpoint/39.ckpt` as a **private**
   Kaggle dataset (any name).
2. Import the notebook. Settings: Accelerator **GPU T4 x2** (MEGA uses one of the two), Internet **On**.
3. Add Input: the step 1 notebook's output, and the checkpoint dataset.
4. Save Version → **Save & Run All**.

Output: `mega_seed0_recheck_and_li_small_speed_test_report.json` + logs.

- **Part A, recheck:** evaluates the seed 0 checkpoint 3 times (neighbour sampling is random) and
  checks the lab's epoch-39 val/test F1, PR-AUC and AUC fall within that noise
  (tolerance: the larger of 0.01 or 3 × sd). PASS means Kaggle reproduces the lab.
- **Part B, speed test:** 3 LI-Small epochs with the lab settings. Reports train time per
  epoch, eval time, peak GPU memory, and how many epochs fit in one ~11 h session for
  (a) the lab settings, 512 iterations/epoch, and (b) the paper's LI config, a full pass per epoch.

## Why a seed must finish in one session

MEGA's `train.auto_resume` reloads the model weights only (from the best checkpoint) and resets
the optimizer, so it is not a true resume. Each LI-Small seed therefore has to fit in one Kaggle
session (12 h limit). Part B tells us the epoch budget that fits.

## Differences from the lab PC (report them)

- GPU: T4 (FP32) vs RTX 4000 Ada (MEGA enables TF32, which only Ampere+/Ada use).
- Python env built with micromamba + pip instead of conda; same version pins.
  `torch_geometric==2.5.2` is inferred from the lab's conda build: confirm on the lab PC.
- 3 data-loader workers (Kaggle has 4 vCPUs) vs 6 on the lab PC. This affects speed only.

## Step 3: LI-Small training, one seed per session (GPU)

Notebook: `kaggle_gpu_mega_pna_li_small_training_one_seed.ipynb` (set `SEED` in its first
parameter cell; Kaggle notebook names used so far: `trace-gpu-mega-pna-li-small-training-seed0`).

1. Import, Accelerator **GPU T4 x2**, Internet **On**.
2. Add Input: the step 1 notebook's output (the processed cache). No checkpoint needed.
3. Save Version → **Save & Run All**.

Same protocol as the lab HI-Small runs: batch 4096 × 8, 512 iterations/epoch, 100-epoch budget,
and the lab early-stop rule (`scripts/summarise_mega_validation_progress.py`, embedded verbatim).
Kaggle-only: training stops cleanly after 11.25 h (Kaggle kills at 12 h; MEGA cannot resume).

Output: `results/mega_pna_li_small_seed<S>_100_epochs_kaggle_t4/` (config, train/val/test
stats, best checkpoint, `validation_progress.md`, `run_summary.json`) and
`logs/<same name>.log`. Download it and copy both into the repo's `results/` and `logs/`.

## Step 4: MEGA score export for the identifier sweep, HI-Small seeds 0-2 (GPU, no training)

Notebook: `kaggle_gpu_mega_pna_hi_small_edge_score_export_for_identifier_sweep_3_seeds.ipynb`.
Use it when the lab PC is out of reach; on the lab PC, run the same script directly
(`identifier_sweep/README_HOW_THE_IDENTIFIER_SWEEP_WORKS.md`, step 1).

1. Make the upload file (if `kaggle/upload/` is empty):
   `git archive --format=zip -o kaggle/upload/trace_mega_pna_hi_small_runs_for_score_export.zip origin/main results/mega_pna_seed0_100_epochs results/mega_pna_seed1_100_epochs results/mega_pna_seed2_100_epochs`
   then `cd identifier_sweep && zip -q ../kaggle/upload/trace_mega_pna_hi_small_runs_for_score_export.zip export_mega_pna_edge_scores_from_checkpoint.py`
   (about 3 MB: three run folders and the export script).
2. Kaggle → Datasets → New Dataset → upload that zip, **Private**, any name
   (e.g. `trace-mega-pna-hi-small-runs-for-score-export`).
3. Import the notebook. Settings: Accelerator **GPU T4 x2**, Internet **On**.
4. Add Input: (1) `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`, (2) the step 1
   notebook's output (processed cache), (3) the private dataset from step 2.
5. Save Version → **Save & Run All**: about 10 min of setup, then a few minutes per seed.

Output: `mega_pna_edge_scores/` (one `.csv.gz` + `_manifest.json` per seed), logs and
`score_export_report.json`. **Check its last table**: every row must say `True` (F1 and PR-AUC
within 0.01 of the lab run). Download `mega_pna_edge_scores/`, never commit the `.csv.gz` files,
and run the sweep on any CPU.

## Step 5: the same export for LI-Small (GPU, no training)

Notebook: `kaggle_gpu_mega_pna_li_small_edge_score_export_for_identifier_sweep.ipynb` (seeds 0 and 1,
checkpoints from `kaggle/results/mega_pna_li_small_seed<S>_100_epochs_kaggle_t4/`).

1. Upload file: `git archive --format=zip -o kaggle/upload/trace_mega_pna_li_small_runs_for_score_export.zip HEAD kaggle/results/mega_pna_li_small_seed0_100_epochs_kaggle_t4 kaggle/results/mega_pna_li_small_seed1_100_epochs_kaggle_t4`
   then `cd identifier_sweep && zip -q ../kaggle/upload/trace_mega_pna_li_small_runs_for_score_export.zip export_mega_pna_edge_scores_from_checkpoint.py`.
2. Private dataset from that zip (used: `trace-mega-pna-li-small-runs-for-score-export`).
3. Inputs: the IBM AML dataset, the step 1 cache notebook output, the private dataset. **Not** the
   HI-Small runs dataset (two export scripts would be found).

Run on 4 Dec as an **interactive session** (Run All): the batch queue ("Save & Run All") sat at
"Queued" for 40+ minutes, the interactive session got a T4 in about a minute. About 15 minutes in
total. In an interactive session the output panel's Download failed for the 84 MB score files;
a cell with `from IPython.display import FileLink; FileLink('mega_pna_edge_scores/<file>')` gave
working download links. Stop the session afterwards (Active Events → Stop Session).
