# MEGA-PNA seed 1: final best model

Seed 1 was run twice; neither run reached the early-stop rule (both ended by an outside stop).

| Attempt | Dates | Ended | Last validated epoch | Best epoch (val F1) | Val F1 | Val PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (`results/mega_pna_seed1_100_epochs_first_attempt_stopped_at_epoch23_2026-11-26/`) | 26 Nov | stopped by user (GPU needed) | 23 | 11 | 0.643 | 0.575 |
| 2 (this folder) | 30 Nov | lab PC shut down after the epoch 27 check (~13:30) | 27 | 27 | **0.669** | **0.608** |

**Chosen model: attempt 2, epoch 27** (`best_model_checkpoint/27.ckpt`), picked by
validation F1 only, the same criterion the code uses within a run.

Test scores of the chosen checkpoint (reported, never used for the choice):

| Test F1 | Test PR-AUC | Precision | Recall |
| --- | --- | --- | --- |
| 0.760 | 0.754 | 0.802 | 0.723 |

Deviation to report: seed 1 trained for only 28 epochs (stopped by the PC time window),
not 100 epochs + the early-stop rule like seed 0 (which stopped at epoch 67, best at 39).
Validation was still improving at epoch 27, so seed 1 is probably slightly under-trained.
