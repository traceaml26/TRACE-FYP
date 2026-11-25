# TR@CE training journal: 25 Nov 2026

One-day record of what was run, what broke, what was decided and why.
Detailed per-epoch numbers live in each run's `results/<run>/validation_progress.md`.

## 1. Baseline B1: XGBoost (env "b1", created today)

Script: `scripts/train_baseline_xgboost_graph_features.py`. Same day-based split as MEGA
(train days 0-5: 3,248,921 tx; val days 6-7: 965,524; test days 8-17: 863,900).

- Graph features: IBM Snap ML Graph Feature Preprocessor (GFP) built 107 features in ~170 s
  (fan-in/out, degree, scatter-gather, temporal cycles, simple cycles up to length 10,
  amount statistics), plus 10 basic transaction features.
- First attempt crashed: 6 values in GFP column gfp_106 exceeded the float32 range (up to
  1.1e40), became inf, and XGBoost rejected them. Fix: convert column by column and clip to
  the float32 limits (logged). Log kept: `logs/baseline_xgboost_with_graph_features_first_attempt_crashed_on_inf_values.log`.

| Model | Test F1 (3 seeds) | Paper | Val F1 | Test PR-AUC |
| --- | --- | --- | --- | --- |
| XGBoost + graph features | 60.57 ± 1.04 | 63.23 | ~0.43 | ~0.59 |
| XGBoost, basic features only | 18.41 ± 0.62 | 19.75 | ~0.11 | ~0.16 |

Caveats: the graph-feature run hit the 2000-tree cap on every seed (best iteration
1994-1999), so it is probably under-trained; the basic-features run picked the top of the
threshold grid (0.95). Possible rerun later with a higher cap / wider grid (validation-based).

Conclusion: graph patterns raise F1 from 18 to 61, so the money-flow topology carries the
signal (supports the TR@CE central claim).

## 2. MEGA-PNA speed test (2 epochs, 6 data-loader workers)

- Epoch wall-clock 301 s and 366 s (was ~350 s with 2 workers); GPU-Util ~90-98%, CPU load
  ~1.2 of 28 cores, peak RAM 6.1 GiB, peak GPU memory 10.8 GB.
- The GPU is the bottleneck, not data loading, so more workers do not help.
- Decision (plan rule): epoch budget 100 per run (~10 h). User asked about 30-50 epochs;
  agreed instead to run seed 0 for 100 and decide 50 vs 100 from its validation curve
  (constant learning rate, so its first 50 epochs equal a 50-epoch run).

## 3. MEGA-PNA seed 0 (100-epoch budget), started 10:02

Command via `scripts/run_mega_pna_and_multi_pna_training.sh mega_pna 0 100` settings: batch 4096 x
accumulation 8, 512 iterations/epoch, num_workers 6, seed 0. Per epoch the model trains on
2,097,152 transactions = 64.5% of the training transactions (shuffled, continuing across
epochs, so ~1.55 epochs = one full pass). Simple random sampling, class weights [1, 7].

Early-stop rule (agreed with the user ~11:15, before any plateau; validation + train only,
never test; same for every run): no stop before epoch 40; stop if (a) neither val F1 nor
val PR-AUC improved by >= 0.005 for 24 epochs, or (b) train loss changed < 1% over 24
epochs and val F1 stalled. Warnings: overfitting (val loss up 3 checks in a row), NaN loss,
log silent > 30 min.

Validation curve (selected points; full table in `results/mega_pna_seed0_100_epochs/validation_progress.md`):

| Epoch | Val F1 | Val PR-AUC | Val loss | Test F1 (report only) |
| --- | --- | --- | --- | --- |
| 3 | 0.000 | 0.289 | 0.0182 | 0.0 |
| 7 | 0.616 | 0.552 | 0.0141 | 71.7 |
| 15 | 0.652 | 0.592 | 0.0130 | 74.4 |
| 23 | 0.613 | 0.600 | 0.0127 | 69.6 |
| 39 | **0.669** (best) | 0.617 | 0.0126 | 77.1 |
| 43 | 0.650 | **0.626** (best) | 0.0125 | 72.6 |
| 55 | 0.666 | 0.625 | 0.0126 | 74.4 |
| 63 | 0.667 | 0.625 | 0.0127 | 73.0 |

Reading: fast learning to ~epoch 15, slow gains to ~epoch 40, then a plateau (val F1
0.61-0.67, PR-AUC 0.61-0.63) while train loss keeps creeping down. F1 jumps between checks
because of the fixed 0.5 threshold; PR-AUC is steadier. No overfitting warning so far.
Best checkpoint: epoch 39 (`results/mega_pna_seed0_100_epochs/best_model_checkpoint/39.ckpt`).
**Final (15:59): early-stop rule (a) fired at epoch 67** (val F1 stalled 28 epochs, PR-AUC
24); the autosave job (`scripts/autosave_and_early_stop_mega_run.sh`) stopped the run and
pushed. 68 epochs trained in ~5 h 57 min (avg 310 s/epoch).

Seed 0 result, best-validation checkpoint = epoch 39:

| Split | F1 | PR-AUC | ROC-AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Validation | 0.669 | 0.617 | 0.989 | 0.807 | 0.571 |
| Test | **0.771** | **0.763** | 0.990 | 0.821 | 0.727 |

Test F1 77.1 vs paper MEGA-PNA 74.01 ± 1.55 (5 seeds) and our XGBoost + graph features
60.57: one seed only, not yet a result to claim. Best epoch 39 < 50, so a 50-epoch budget
would have given the identical seed-0 result.

## 4. Infrastructure changes today

- Team repo on GitHub: github.com/traceaml26/TRACE-FYP. Token stored in the private
  git credential store on this PC; progress saves commit and push automatically.
- All files renamed to self-explanatory names (rule now in CLAUDE.md).
- `scripts/run_mega_pna_and_multi_pna_training.sh <model> <seed> <epochs>` reproduces the
  exact run settings; `scripts/save_mega_run_progress.sh` saves results, the best checkpoint
  (also into git), the D: backup and pushes; `scripts/summarise_mega_validation_progress.py`
  applies the early-stop rule; `scripts/wait_for_next_mega_validation.sh` watches a run.
- Save script works on a second lab PC (optional D: backup, pull --rebase before push).

## 5. Open decisions / next steps

1. When seed 0 stops: decide 50 vs 100 epochs for the remaining runs from its curve
   (best val F1 came at epoch 39, inside the first 50).
2. Seeds 1 and 2, then Multi-PNA seed 0, same script and budget. Seed 1 possibly on the
   second lab PC (same GPU required; note it in the report).
3. Kaggle T4: not for full MEGA runs (12 h session limit, slower GPU, best-only checkpoints);
   possible for the B1 rerun or a short speed test.
4. Deviations to report: batch/accumulation, 512 iters/epoch, epoch budget + early stop,
   3 seeds instead of 5, float32 clipping in B1, 6 workers.
