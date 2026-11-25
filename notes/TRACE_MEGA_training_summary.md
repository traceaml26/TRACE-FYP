# TR@CE: MEGA-PNA training, what we did and how (as of 24 Nov 2026)

Context for any reader (human or LLM): TR@CE is our FYP, a graph-ML system that detects
money-mule rings in bank/wallet transaction data. Agent A5 (Detection) uses a GNN called
MEGA-PNA as its main detector (score M). This file records exactly how we set up and
ran MEGA-PNA training so far. Status: setup done and a 4-epoch pipeline test passed;
full training runs not started yet.

## 1. Model and code

- Model: MEGA-PNA (Bilgi & Atasu, "MEGA: Message Passing Neural Networks for
  Multigraphs with EdGe Attributes", TMLR 2026; earlier arXiv 2412.00241).
- Code: official repo github.com/hcagri/MEGA-GNN-TMLR (MIT licence). We use it
  unmodified. Its exact commit is recorded in setup/mega_gnn_official_repo_commit_used.txt.
- Why this model: best published result on AMLworld HI-Small, minority-class
  F1 74.01 ± 1.55 (5 seeds), vs Multi-PNA 68.16 and GFP+XGBoost 63.23.
- Side benchmark: Multi-PNA (+edge updates), same repo, config
  configs/PNA/AML-Small-HI-Multi-PNA.yaml. Not run yet.

## 2. Dataset

- AMLworld (IBM, Altman et al., NeurIPS 2023), file HI-Small_Trans.csv from Kaggle
  dataset ealtman2019/ibm-transactions-for-anti-money-laundering-aml.
- 5,078,345 transactions, 515,088 accounts, 5,177 laundering (0.10%), 18 days.
- Location: ~/data/AML/Small-HI/raw/HI-Small_Trans.csv (454 MB).
- Not used: Medium/Large files (too much RAM and time; the paper reports no Large results).

## 3. Machine and environment

- Lab PC: NVIDIA RTX 4000 Ada (20 GB), Windows, driver 596.71.
- Linux via WSL2: Ubuntu 22.04, disk moved to D:\WSL\Ubuntu (C: was nearly full).
  Folders D:\WSL and D:\TRACE_backup are locked to our Windows account.
- Conda env "megagnn": Python 3.9, PyTorch 2.2.2, CUDA 11.8, PyG + torch_scatter /
  torch_sparse / pyg_lib built for torch 2.2 + cu118. Exported to
  setup/conda_env_for_mega_gnn.yml and setup/pip_packages_for_mega_gnn.txt.

Setup steps (in order):
1. Install Miniconda; accept conda channel terms (conda tos accept ...).
2. git clone the repo; conda env create -f env.yaml; conda activate megagnn.
3. conda install pytorch==2.2.2 ... pytorch-cuda=11.8; check torch.cuda.is_available() = True.
4. conda install pyg -c pyg; pip install -r requirements.txt.
5. genagg: install NON-editable (cd genagg && pip install .). Editable install caused
   "cannot import name 'GenAgg'" because the outer genagg/ folder shadowed the package.
6. pip install datatable.
7. Build the C++ port-numbering extension: cd MegaGNN/cpp && python setup.py build_ext --inplace.
8. Missing runtime deps: pip install "torchmetrics<1.6" yacs pyyaml tensorboardX networkx
   ogb gdown seaborn deepsnap "numpy<2".

## 4. Preprocessing (done automatically by the repo on first run, then cached)

1. Formatting (format_dataset): text CSV -> formatted_transactions.csv.
   Timestamp -> seconds from the start of day 1; bank+account -> integer account id;
   currencies and payment format -> integer codes; rows sorted by time.
2. Graph: nodes = accounts, directed edges = transactions (multigraph: repeat transfers
   between the same pair kept as separate edges).
3. Features used. Edges (4): Timestamp, Amount Received, Received Currency, Payment
   Format. Nodes: none (a placeholder of 1s, which becomes 0 after normalisation).
   Account ids are never model inputs.
4. Split by day, closest to 60/20/20 by transaction count: train days 0-5 (~3.25M tx),
   validation days 6-7, test days 8-17. Transductive: the validation graph contains
   train+val edges, the test graph all edges; each split is scored only on its own edges.
5. Normalisation: z-score of edge features, computed per split graph.
6. Extra structure: reverse edges (for both-direction message passing) and
   simp_edge_batch, a group id per (sender, receiver) pair used by MEGA's stage-1
   multi-edge aggregation. Port numbers are computed but not used by MEGA.
7. Cached to ~/data/AML/Small-HI/processed/*.pt.

## 5. Model as built (config configs/PNA/AML-Small-HI-MEGA-PNA.yaml)

- 79,171 parameters. Edge encoder 4 -> 20; node encoder (placeholder + ego id) -> 20.
- 2 MEGA layers: stage 1 groups parallel edges per account pair (PNA aggregator),
  stage 2 PNA message passing over partners in both directions, then edge updates.
- Head: [sender 20 + receiver 20 + edge 20] = 60 -> 50 -> 25 -> 1 logit per transaction.
- Sampling: LinkNeighborLoader, up to 100 neighbours per hop, 2 hops; ego ids on.

## 6. Training settings

| Setting | Paper config | What we use | Why |
| --- | --- | --- | --- |
| Batch size | 8192 | 4096 | Out of GPU memory under WSL at 8192 |
| Gradient accumulation | 4 | 8 | Keeps 32,768 transactions per update |
| Batches per epoch | 256 | 512 | Keeps ~2.1M transactions per epoch |
| Loss | weighted CE [1, 7] | same | Laundering is rare (0.10%) |
| Optimiser | Adam, lr 0.0008, wd 1e-5 | same | |
| Max epochs | 400 | 4 in the test; real budget TBD | Time (see section 8) |
| Validation | every 4 epochs, keep best val F1 | same (every 2 in the test) | |
| Seeds | 5 | plan: 3 for MEGA, 1 for Multi-PNA (3 later) | Time |

Other run fixes:
- export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (reduces GPU memory fragmentation).
- out_dir must be an absolute path; the repo doubles relative paths and crashes.
- wandb.use False (the config has Weights & Biases logging on by default).

Test command used:
```
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m MegaGNN.main --cfg configs/PNA/AML-Small-HI-MEGA-PNA.yaml \
  dataset.dir $HOME/data out_dir $HOME/MEGA-GNN-TMLR/results_test \
  wandb.use False seed 0 optim.max_epoch 4 train.eval_period 2 \
  train.batch_size 4096 optim.batch_accumulation 8 train.iter_per_epoch 512
```

## 7. Results of the 4-epoch pipeline test (seed 0), a check only, not a reported result

| Epoch | Train loss | Val F1 | Val PR-AUC | Test F1 | Test PR-AUC | Test AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.168 | 0.00 | 0.020 | 0.00 | 0.037 | 0.94 |
| 3 | 0.016 | 0.19 | 0.332 | 0.32 | 0.469 | 0.99 |

Reading: the model learns quickly (ranking first, then confidence). F1 is 0 at first
because no score crosses the 0.5 threshold yet. Random PR-AUC is about the laundering
rate (~0.0015), so 0.47 is far above chance. Decisions must use validation, not test.

## 8. Timing (important for planning)

- Wall-clock time per epoch: ~350 s (the logged time_epoch of ~80 s covers only part of
  the work). Validation + test pass: ~65 s.
- Full paper protocol, 400 epochs, is ~41 h per seed on this setup. Too slow for the
  7 Dec FYP-I evaluation.
- Planned fixes (next session): more data-loader workers (num_workers ~6) if the GPU is
  under-used; a smaller epoch budget (e.g. 100) reported as a deviation.

## 9. Known protocol caveats (for the report)

- Normalisation statistics are computed per split graph, so test-period feature values
  affect the scaling (no labels involved). Same as the Multi-GNN/MEGA protocol.
- Currency and payment format are integer codes z-scored like numbers. A possible later
  improvement (reported separately as our change): categorical embeddings and
  train-only normalisation.

## 10. Next steps

1. B1 baseline: GFP + XGBoost (script train_baseline_xgboost_graph_features.py, separate conda env with
   Python 3.10 for Snap ML), 3 seeds, plus a raw-feature ablation. Uses the same
   day-based split as MEGA.
2. Speed test (2 epochs, num_workers 6), then launch MEGA seed 0 in tmux with the chosen
   epoch budget; then seeds 1 and 2; then Multi-PNA seed 0.
3. After each run: copy logs/results to D:\TRACE_backup and push to the team GitHub repo.
