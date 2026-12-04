# E3 identifier sweep: HI-Small and LI-Small (4 December 2026)

Everything for experiment E3 (the identifier sweep) in one folder: code, Kaggle notebooks, results,
logs and plain-language write-ups. Self-contained: nothing elsewhere in `main` is changed.

**Start here:** `notes/trace_progress_report_2026-12-04_e3_identifier_sweep_results_and_project_status.pdf`
(what was done, results, meaning, project status) and
`notes/option1_identifier_edges_in_ring_assembly_explained_2026-12-04.pdf` (Option 1).

## What E3 tests

Synthetic phone, device and email values (teammate's overlay v1.1) are attached to every AMLworld
account. Ring members share them at six levels (100, 75, 50, 25, 10, 0%). At each level we count how
many true laundering rings each line recovers on the test split:

| Line | Sees | How it finds rings |
|---|---|---|
| B2 linkage alone | identifiers only | union-find over values held by 2+ owners |
| GNN alone (MEGA-PNA) | transfers only | M >= theta_M, Leiden on transfers between flagged accounts |
| Full TR@CE (account fusion) | both | sigmoid(wM*M + wL*L + wN*log(1+N) + b) >= theta_s, Leiden |
| Option 1 (identifier edges) | both | GNN-flagged accounts, Leiden on transfers + shared-identifier edges |

Weights, thresholds and Leiden settings are fitted on validation only; test is only reported.
MEGA never sees identifiers in any line.

## Headline results (test, laundering attempts)

| | HI-Small (3 seeds, 135 rings) | LI-Small (2 seeds, 37 rings) |
|---|---|---|
| B2 linkage at 100% / 0% sharing | 107 / 1 | 26.5 / 0.5 |
| GNN alone (any level) | **107 (0.795)** | **23 (0.62)** |
| Account fusion at 100% / 0% | 105 / 104 | 24.5 / 23 |
| Target 1 (recall at 0% ÷ at 100%, pass ≥ 0.70) | 0.99 | 0.94 |
| Target 2 (share of B2-missed rings found, pass ≥ 0.30) | 0.73 | 0.59 |
| Union ceiling of B2 + GNN at 100% | 122 | 32 |
| Option 1 precision / rings, 100% vs 0% sharing | 0.46 / 170 vs 0.28 / 282 | 0.20 / 124 vs 0.14 / 170 |

- **Core claim supported:** with zero shared identifiers, linkage finds about nothing; MEGA still
  finds 80% (HI) and 62% (LI) of rings. Both targets pass on every dataset and sensitivity variant.
- **Account fusion adds ~0 recall on HI;** identifiers help more on LI, where the GNN is weaker.
- **Option 1** gives a cleaner, shorter case list when identifiers are shared, not more rings.
  Report it as Option 1 at 0% vs 100% sharing (same settings): part of its gain over GNN alone is a
  finer Leiden setting. Preliminary: the simulated identifiers are near-perfect gang labels.
- **Sensitivity variants** (bg0, bg5 = 0% / 5% innocent background sharing; pool1, pool3 = 1 / 3
  shared values per type): GNN and Option 1 stable; B2 precision 0.38 (bg0) → 0.045 (1%) → 0.011 (bg5)
  on HI. Random background pairs rarely touch flagged accounts, so bg5 does not stress Option 1; a
  "noise near mules" variant is still needed.

## Layout

| Folder | Contents |
|---|---|
| `code/` | sweep, score export, union check, Option 1, toy-data tester; `README_HOW_THE_IDENTIFIER_SWEEP_WORKS.md` has the full method |
| `kaggle_notebooks/` | MEGA score-export notebooks (HI-Small seeds 0-2, LI-Small seeds 0-1) |
| `results/identifier_sweep_e3_{hi_small_mega_pna_3_seeds,li_small_mega_pna_2_seeds}_overlay_v1_1[_sensitivity_<v>]/` | main sweep |
| `results/identifier_sweep_e3_union_check_b2_linkage_vs_gnn_rings_{hi_small_3_seeds,li_small_2_seeds}/` | union check |
| `results/identifier_sweep_e3_option1_identifier_edges_in_ring_assembly_{hi_small_3_seeds,li_small_2_seeds}[_sensitivity_<v>]/` | Option 1 |
| `results/mega_pna_edge_score_export_{hi_small_3_seeds,li_small_2_seeds}_kaggle_t4/` | export manifests and self-checks (all within 0.01 of the training runs) |
| `logs/` | every run log, and the overlay-variant generation logs |
| `notes/` | the two PDF write-ups |

Each results folder has a `*_summary.md` (read this) and a `*_results.json` (every number).

## How to rerun

Not committed (data): the MEGA score files (`*.csv.gz`, from the Kaggle notebooks) and the overlay
(teammate's `AMLWorld` zip, 3 Dec, with `make_identifier_overlay.py`). Then, from this folder:

```
pip install -r code/requirements_identifier_sweep.txt
python code/run_identifier_sweep.py --scores <score files> --overlay-dir <AMLWorld>/overlay \
  --patterns <AMLWorld>/HI-Small_Patterns.txt --out-dir results/<name>
python code/check_union_of_b2_linkage_and_gnn_rings.py   (same arguments)
python code/run_identifier_sweep_with_identifier_edges_in_ring_assembly.py (same arguments) \
  --main-results results/<name>/identifier_sweep_results.json
```

LI-Small: use `overlay_LI-Small` and `LI-Small_Patterns.txt`. Variants: regenerate with
`make_identifier_overlay.py --background <0|0.05|0.01> --pool-size <2|2|1|3>` (no `--trans` needed;
it added 0 accounts), then point `--overlay-dir` at the output.

## Where the rest lives

- MEGA HI-Small training runs: `results/mega_pna_seed{0,1,2}_100_epochs/` in `main`.
- LI-Small training runs (Kaggle) and the full Kaggle notebook builder: branch `kaggle/li-small-setup`
  (`kaggle/results/`, `kaggle/build_kaggle_notebooks.py`, `kaggle/HOW_TO_RUN_THE_KAGGLE_NOTEBOOKS.md`).

## Open

LI-Small seed 2 (not trained), a "noise near mules" overlay variant, an identifier-aware GNN (FYP-II).
