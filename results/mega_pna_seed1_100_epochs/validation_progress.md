# Training progress

- Latest validation: epoch 3 (training at epoch 3).
- Val F1 best 0.4886 at epoch 3 (0 epochs since +0.005).
- Val PR-AUC best 0.4130 at epoch 3 (0 epochs since +0.005).
- Train loss change over last 24 epochs: n/a yet (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2531 | 0.0305 | 0.0000 | 0.0346 | 0.0000 |
| 3 | 0.0159 | 0.0176 | 0.4886 | 0.4130 | 0.5961 |
