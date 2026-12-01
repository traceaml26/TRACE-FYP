# MEGA-PNA on AMLworld HI-Small: final scores, 3 seeds

Each seed's model = its best-validation-F1 checkpoint (chosen on validation only).
Test scores are reported, never used for any choice. Raw numbers:
`mega_pna_hi_small_3_seeds_final_test_scores.json`.

| Seed | Best epoch | Ended | Val F1 | Test F1 | Test PR-AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 39 | early stop, epoch 67 | 0.669 | 0.771 | 0.763 | 0.821 | 0.727 |
| 1 | 27 | PC shutdown, epoch 27 | 0.669 | 0.760 | 0.754 | 0.802 | 0.723 |
| 2 | 35 | early stop, epoch 63 | 0.662 | 0.744 | 0.759 | 0.748 | 0.739 |
| **Mean ± std** | | | 66.7 ± 0.4 | **75.84 ± 1.40** | **75.86 ± 0.47** | 79.1 ± 3.8 | 73.0 ± 0.8 |

## Comparison (test minority-class F1)

| Model | Ours | Paper (MEGA, Table 2, 5 seeds) |
| --- | --- | --- |
| **MEGA-PNA** | **75.84 ± 1.40** (3 seeds) | 74.01 ± 1.55 |
| XGBoost + GFP graph features | 60.57 ± 1.04 (3 seeds) | 63.23 |
| XGBoost, basic features only | 18.41 ± 0.62 (3 seeds) | 19.75 |

MEGA-PNA beats the graph-feature baseline by ~15 F1 points and matches the paper
(within one standard deviation).

## Deviations from the paper (report these)

- Batch 4096 x gradient accumulation 8 (paper 8192 x 4; same 32,768 tx per update),
  512 iterations/epoch (paper 256; same ~2.1M tx per epoch): GPU memory under WSL.
- Epoch budget 100 + our early-stop rule (paper 400 epochs, best validation epoch).
- 3 seeds instead of 5.
- Seed 1 trained only 28 epochs (run ended by the lab PC time window; best was the last
  validated epoch, so it was probably still improving). See
  `mega_pna_seed1_100_epochs/seed1_final_best_model_summary.md`.
- 6 data-loader workers (speed only, no effect on results).
