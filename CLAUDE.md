# TR@CE FYP: context for Claude Code

This file is the project memory for Claude Code sessions on the lab PC. Read it fully
before doing anything. The detailed setup log is in notes/TRACE_MEGA_training_summary.md.

## Who and what

- Team FYP "TR@CE" (Transaction Regulatory and Compliance Engine): detects money-mule
  rings in Pakistani bank/EMI transaction data from the shape of money flow, not from
  shared identifiers. FYP-I evaluation: 7 December 2026.
- Architecture: six agents (A1 Ingestion, A2 Graph, A3 Screening, A4 Typology,
  A5 Detection, A6 Reporting), plus orchestration (fusion + gates) and an audit service.
- A5 scores: M = MEGA-PNA (main GNN), B = B1 GFP + XGBoost, L = B2 identifier
  linkage, T = typology rules. Fusion: s = sigmoid(wM*M + wB*B + wL*L + wT*T + b),
  fitted on validation only. Gates: theta (warning), tau (case, with decay lambda).
- Central claim (E3, identifier sweep): when mules share no phone/device/CNIC, linkage
  fails but transaction topology still finds the ring. The GNN sees transfers ONLY,
  never identifiers.
- The user prefers short, concise answers and plain explanations.

## Machine

- Windows lab PC, NVIDIA RTX 4000 Ada (20 GB). Work happens in WSL2 Ubuntu-22.04
  (user trace0609), whose disk lives on D:\WSL\Ubuntu.
- Shared PC: never touch other users' files; keep everything under /home/trace0609.

## Paths

- MEGA code (official, unmodified, MIT): ~/MEGA-GNN-TMLR
  (github.com/hcagri/MEGA-GNN-TMLR). Do NOT edit files in this repo; pass settings
  as command-line overrides instead.
- Data: ~/data/AML/Small-HI/raw/HI-Small_Trans.csv (AMLworld HI-Small, 5,078,345 tx,
  5,177 laundering, 515,088 accounts). Processed cache: ~/data/AML/Small-HI/processed/.
- Team repo (our own code, logs, notes): ~/trace-fyp (pushed to GitHub).
- Backups: /mnt/d/TRACE_backup.
- Conda envs: "megagnn" (Python 3.9, torch 2.2.2, CUDA 11.8) for MEGA;
  "b1" (Python 3.10, snapml, xgboost) for the B1 baseline (create it if missing).

## How to run MEGA-PNA (validated 24 Nov)

Always:
- conda activate megagnn; cd ~/MEGA-GNN-TMLR
- export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
- out_dir and dataset.dir must be ABSOLUTE paths (relative ones get doubled and crash).
- wandb.use False
- Memory fix (8192 OOMs under WSL): train.batch_size 4096 optim.batch_accumulation 8
  train.iter_per_epoch 512 (same 32,768 tx per update and ~2.1M tx per epoch as the paper).
- Run long jobs inside tmux and tee to a log file.

Template:
```
python -m MegaGNN.main --cfg configs/PNA/AML-Small-HI-MEGA-PNA.yaml \
  dataset.dir $HOME/data out_dir $HOME/MEGA-GNN-TMLR/results \
  wandb.use False seed <S> optim.max_epoch <E> \
  train.batch_size 4096 optim.batch_accumulation 8 train.iter_per_epoch 512 \
  num_workers <W> 2>&1 | tee ~/trace-fyp/logs/mega_pna_seed<S>_<E>_epochs.log
```
Preferred: scripts/run_mega_pna_and_multi_pna_training.sh <mega_pna|multi_pna> <seed> <epochs>
(inside tmux) runs exactly this, with timestamped logs and self-explanatory names.
Side benchmark: same command with configs/PNA/AML-Small-HI-Multi-PNA.yaml
(log name multi_pna_seed<S>_<E>_epochs.log).

Naming rule: every file/folder name must explain its contents on its own
(model, feature set, seeds/epochs, run type), e.g.
results/baseline_xgboost_with_graph_features/test_scores_3_seeds.json.

## Current status (24 Nov)

- Setup complete. 4-epoch test of MEGA seed 0 passed: epoch 3 val F1 0.19,
  test F1 0.32, test PR-AUC 0.47 (pipeline check only, not a result).
- Wall-clock ~350 s per epoch with num_workers 2 (logged time_epoch ~80 s is partial).
- B1 done (25 Nov), script scripts/train_baseline_xgboost_graph_features.py, env "b1":
  XGBoost + GFP graph features test F1 60.57 ± 1.04 (paper 63.23); basic features only
  18.41 ± 0.62 (paper 19.75). Caveats: GFP run hit the 2000-tree cap on every seed;
  basic-features run picked the top threshold (0.95) of the grid; 6 GFP values in
  gfp_106 exceeded float32 and are clipped. Results in results/baseline_xgboost_*/.
- Speed test done (25 Nov), num_workers 6: epochs took 301 s and 366 s wall-clock (was
  ~350 s with 2 workers), GPU-Util mean 89% (~98% while training), CPU load ~1.2,
  peak RAM 6.1 GiB, peak GPU mem 10.8 GB. The GPU is the bottleneck, not data loading,
  so more workers do not help. Decision per plan: epoch budget = 100 for every run
  (~10 h per run including validation). Logs: logs/mega_pna_speed_test_2_epochs_6_workers*.
- Seed 0 (100 epochs, num_workers 6) started 25 Nov 10:02 in tmux "mega_seed0", log
  logs/mega_pna_seed0_100_epochs.log, out_dir ~/MEGA-GNN-TMLR/results_mega_pna_seed0_100_epochs.
  Early-stop rule (revised with user 25 Nov ~11:15, before any plateau; never uses test;
  same for all runs; report as a deviation), in scripts/summarise_mega_validation_progress.py:
  no stop before epoch 40; then stop if (a) neither val F1 nor val PR-AUC improved by
  >= 0.005 for 24 epochs, or (b) train loss changed < 1% over 24 epochs AND val F1 did
  not improve by 0.005 in that time. Warnings only: overfitting (val loss up 3 checks in
  a row while train loss falls). Alerts: NaN/inf loss, log silent > 30 min.
  Best-val-F1 checkpoint kept by ckpt_best.
  After seed 0: if val F1 is flat by ~epoch 50, use 50 epochs for the other runs and
  report seed 0's best checkpoint within its first 50 epochs.
- Seed 0 DONE 25 Nov 15:59: early stop at epoch 67, best val F1 0.669 at epoch 39;
  that checkpoint: test F1 0.771, test PR-AUC 0.763 (journal: notes/training_journal_2026-11-25.md).
  Budget DECIDED with user 26 Nov: 100 epochs + the same early-stop rule for seeds 1, 2
  and Multi-PNA (same protocol as seed 0).
  Launch each run together with scripts/autosave_and_early_stop_mega_run.sh in its own tmux.
- Seed 1 DONE (cut short): attempt 1 stopped by user at epoch 23 (26 Nov); attempt 2
  ended by PC shutdown after epoch 27 (30 Nov). Chosen by val F1: attempt 2 epoch 27,
  val F1 0.669, test F1 0.760, test PR-AUC 0.754
  (results/mega_pna_seed1_100_epochs/seed1_final_best_model_summary.md).
- Seed 2 DONE 1 Dec 15:31: early stop at epoch 63, best val F1 0.662 at epoch 35,
  test F1 0.744.
- MEGA-PNA 3-seed result: test F1 75.84 ± 1.40, test PR-AUC 75.86 ± 0.47 (paper 74.01 ± 1.55)
  in results/mega_pna_hi_small_3_seeds_final_test_scores.md (+ .json).
- Multi-PNA+EU seed 0 (edge_updates, ports, reverse_mp on): first attempt 11:57 wrongly
  used MEGA's batch settings (4096x8x512; learned very slowly), stopped at epoch 3 and
  kept as results/multi_pna_seed0_100_epochs_first_attempt_wrong_batch_settings_stopped_epoch3.
  Restarted 12:36 with Multi-PNA's own paper settings (2048 x accum 4, 256 iters/epoch);
  the runner script now sets batch settings per model. Planned stop 15:40 (lab PC shuts
  down 16:00). tmux multi_pna_seed0 + autosave_multi_pna_seed0.
- Next: E3 pipeline (MEGA inference scores, identifier generator, B2 linkage, fusion, sweep).
  Save progress: scripts/save_mega_run_progress.sh (repo results + D: + checkpoint + commit).

## Plan, in order

1. B1: DONE 25 Nov (see Current status). Do not run B1 at the same time as a GNN run.
2. Speed test: MEGA, 2 epochs, train.eval_period 100, num_workers 6 (and check nproc /
   free -g / GPU-Util). If GPU-Util was low and epoch time drops a lot, keep more workers.
3. Epoch budget: 100 per run at ~350 s/epoch; 200 if the speed fix roughly halves epoch
   time. The SAME budget for every seed and for Multi-PNA.
4. Runs: MEGA seeds 0, 1, 2; then Multi-PNA seed 0. After seed 0, inspect the validation
   F1 / PR-AUC curve: if still clearly rising at the end, raise the budget for all runs.
5. After every run: copy logs/results to ~/trace-fyp and /mnt/d/TRACE_backup, commit and
   push.

## Rules

- Decisions (epoch budget, settings, thresholds) use VALIDATION metrics only. Test
  scores are reported, never tuned on.
- Report every deviation from the paper (batch/accumulation change, epoch budget, seeds).
- Reference numbers (MEGA paper, Table 2, minority F1, 5 seeds): HI-Small
  MEGA-PNA 74.01 ± 1.55, Multi-PNA 68.16, GFP+XGBoost 63.23, Multi-GIN 64.79, GIN 28.70.
- Never commit data files (*.csv) or credentials. Never pip/conda-upgrade torch in
  "megagnn".
- Ask the user before deleting files, killing someone else's GPU job, or changing the
  plan above.
