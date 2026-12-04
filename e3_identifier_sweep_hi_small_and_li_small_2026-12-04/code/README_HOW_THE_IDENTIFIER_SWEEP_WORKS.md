# Identifier sweep (E3) on AMLworld HI-Small

Design: `identifier_sweep_E3_explained_v3.pdf` (4 Dec 2026). This folder implements it.

| Line | Sees | How it finds rings |
|---|---|---|
| B2 linkage alone | identifiers only | union-find over phone, device and email values held by 2+ owners (regno = owner) |
| GNN alone | transfers only | account M ≥ θ_M → Leiden on the transfers between flagged accounts |
| Full TR@CE | both | s = σ(wM·M + wL·L + wN·log(1+N) + b) ≥ θ_s → Leiden on transfers |
| Full TR@CE without N | both | ablation: s = σ(wM·M + wL·L + b) |

All weights, thresholds and Leiden's γ are fitted on validation and then frozen. The test split is
only reported. MEGA seed i is paired with overlay seed i.

## Step 1: export MEGA's scores (lab PC, GPU, no training)

Conda env `megagnn`, inside tmux, once per seed (the validation and test pass takes about a minute):

```
conda activate megagnn && cd ~/trace-fyp
for S in 0 1 2; do
  python identifier_sweep/export_mega_pna_edge_scores_from_checkpoint.py \
    --run-dir ~/trace-fyp/results/mega_pna_seed${S}_100_epochs \
    --mega-repo ~/MEGA-GNN-TMLR --data-dir ~/data \
    --out-dir ~/data/AML/Small-HI/mega_pna_edge_scores_for_identifier_sweep \
    2>&1 | tee logs/export_mega_pna_edge_scores_seed${S}.log
done
```

**No lab PC?** The Kaggle notebook
`kaggle/kaggle_gpu_mega_pna_hi_small_edge_score_export_for_identifier_sweep_3_seeds.ipynb` runs
the same script on a T4 (`kaggle/HOW_TO_RUN_THE_KAGGLE_NOTEBOOKS.md`, step 4).

It uses MEGA's own code unmodified, matches every score to its CSV row, and stops if anything
disagrees. It needs only MEGA's processed cache and the original CSV. Tested 4 Dec on the real
5,078,345-row CSV against an independent rebuild of MEGA's processing: the account ids are
identical, 97.2% of scores land on their exact CSV row, and the other 2.8% are exact duplicates
(same minute, same accounts, same label), which are interchangeable for E3. A CSV with one
changed label is refused. Each run writes `mega_pna_<dataset>_seed<S>_epoch<E>_edge_scores_val_test.csv.gz`
(data: never commit) and a `_manifest.json` (safe to commit). **Check the manifest:** its
`self_check_against_training_run` must show F1 and PR-AUC within 0.01 of the training run's own
numbers. A larger gap means something is wrong.

Run on Kaggle T4 on 4 Dec: HI-Small seeds 0-2 (test F1 0.7713 / 0.7608 / 0.7445 vs lab 0.7712 /
0.7604 / 0.7435) and LI-Small seeds 0-1 (test F1 0.4639 / 0.4537 vs 0.4654 / 0.4519); all within
0.01. Reports: `results/mega_pna_edge_score_export_{hi_small_3_seeds,li_small_2_seeds}_kaggle_t4/`.

## Step 2: run the sweep (any CPU, about 2 minutes)

```
pip install -r identifier_sweep/requirements_identifier_sweep.txt
python identifier_sweep/run_identifier_sweep.py \
  --scores <export dir>/mega_pna_hi_small_seed0_epoch39_edge_scores_val_test.csv.gz \
           <export dir>/mega_pna_hi_small_seed1_epoch27_edge_scores_val_test.csv.gz \
           <export dir>/mega_pna_hi_small_seed2_epoch35_edge_scores_val_test.csv.gz \
  --overlay-dir <AMLWorld>/overlay --patterns <AMLWorld>/HI-Small_Patterns.txt \
  --out-dir results/identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1
```

Outputs: `identifier_sweep_summary.md` (read this first) and `identifier_sweep_results.json`.

## What the summary reports

- Ring recall per level for each line, with counts (e.g. "41/135"), mean ± sd over seeds,
  against the measured pair share. This is the main result.
- Target 1 (recall at 0% ÷ at 100%, pass ≥ 0.70) and Target 2 (share of B2-missed rings found,
  mean over levels with measured share < 50%, pass ≥ 0.30). Each has a bootstrap 95% interval
  over test rings, for full TR@CE and for the without-N ablation.
- Ring precision, purity, the number of predicted rings and the number of flagged accounts.
- Extra views: Louvain; merged groups as the ring unit; the 86 attempts wholly in test; test
  before 11 September; θ = 0.5.
- A check that is not in v3: fusion fitted per level instead of pooled.
- The fitted weights, θ and γ, and the export coverage (transfers MEGA's sampler never scored).

## Choices made in the code (where v3 leaves room)

- **Links for L** join accounts of *different* owners only. B2's union-find groups are the same
  either way.
- **Ring membership** uses only accounts active in the window: B2 groups are cut to the accounts
  with a transfer in that split, so all lines are scored on the same accounts.
- **Account label** (fusion fitting, θ, purity): 1 if the account is party to a laundering transfer
  in that window.
- **Grids:** Leiden CPM γ ∈ {0.001 … 1.0}; Louvain modularity resolution ∈ {0.1 … 20}; each tuned
  by validation ring F1 (mean over the six levels for fusion).
- **Fusion:** logistic regression with L2 = 1 on the weights (not the intercept), so they stay
  finite when N nearly separates the classes.
- **Not done yet:** US-dollar amount as Leiden edge weight (ablation; needs exchange rates).

## Testing without the real export

`make_toy_dataset_for_testing_the_identifier_sweep.py` writes FAKE score files from the real
CSV: day-based split and random M drawn from each transfer's label. Add `--missed-ring-share 0.4`
to hide whole rings from the fake GNN. Only for testing the code. **Not a result.**

Checked 4 Dec on fake scores, with the real transfers, patterns and overlay:
- 370 attempts and 210 groups, and rings.csv matches the patterns file.
- 135 test rings by the median rule; 86 attempts wholly in test, matching v3; 76 validation rings.
- regno and entity_id are one-to-one.
- The B2 curve falls 0.80 → 0.75 → 0.58 → 0.15 → 0.03 → 0.01 over the six levels.
- L, N, the B2 groups and the two-sided rule pass hand-made cases, including the giant-group cheat.
- A full 3-seed × 6-level run takes about 90 s on a laptop.

## Extra analyses (4 Dec)

**Union check** (`check_union_of_b2_linkage_and_gnn_rings.py`): which test rings B2 and GNN alone each
find, their union (the ceiling for any fusion of the two), and what pooling both ring lists costs in
ring precision. Diagnostic only. Same arguments as the sweep.

**Option 1, identifier edges in ring assembly** (`run_identifier_sweep_with_identifier_edges_in_ring_assembly.py`):
MEGA stays identifier-free. Flag accounts with M >= theta_M, optionally add identifier-linked
accounts with M >= alpha * theta_M, then run Leiden on transfers plus shared-identifier edges
(weight w_id / (owners holding the value - 1)). alpha, w_id and gamma are tuned on validation ring
F1, pooled over levels; alpha 1 with w_id 0 reproduces GNN alone exactly (asserted). Needs
`--main-results` (the sweep's JSON) for the account-fusion column. Report the fair identifier
effect as Option 1 at 0% vs at 100% sharing (same settings), because part of its gain over GNN alone
comes from a finer gamma.

**Sensitivity overlays:** the teammate's `make_identifier_overlay.py` (v1.1) regenerates the
`overlay_sensitivity*/` settings (bg0, bg5 = 0% / 5% innocent background sharing; pool1, pool3 = 1 / 3
pooled values per type). Regenerated 4 Dec; every `overlay_report.csv` matched the teammate's exactly.
Note: background pairs are random, so they almost never touch GNN-flagged accounts; bg5 does not
stress Option 1. A "noise near mules" variant is still needed.

## Results (4 Dec)

| Folder under `results/` | What |
|---|---|
| `identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1[_sensitivity_<v>]/` | main sweep, HI-Small |
| `identifier_sweep_e3_li_small_mega_pna_2_seeds_overlay_v1_1[_sensitivity_<v>]/` | main sweep, LI-Small (seed 2 not trained) |
| `identifier_sweep_e3_union_check_b2_linkage_vs_gnn_rings_{hi_small_3_seeds,li_small_2_seeds}/` | union check |
| `identifier_sweep_e3_option1_identifier_edges_in_ring_assembly_{hi_small_3_seeds,li_small_2_seeds}[_sensitivity_<v>]/` | Option 1 |

Headline (test, attempts): at 0% sharing B2 finds 1/135 (HI) and 0/37 (LI); GNN alone 107/135 and
23/37. Both proposal targets pass on every dataset and variant. Option 1 at 100% vs 0% sharing:
ring precision 0.46 vs 0.28 and 170 vs 282 rings (HI); 0.20 vs 0.14 and 124 vs 170 (LI); attempt
recall unchanged. Plain-language write-ups: `notes/trace_progress_report_2026-12-04_*.pdf` and
`notes/option1_identifier_edges_in_ring_assembly_explained_2026-12-04.pdf`.
