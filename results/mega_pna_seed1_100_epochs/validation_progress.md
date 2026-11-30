# Training progress

- Latest validation: epoch 7 (training at epoch 7).
- Val F1 best 0.6190 at epoch 7 (0 epochs since +0.005).
- Val PR-AUC best 0.5538 at epoch 7 (0 epochs since +0.005).
- Train loss change over last 24 epochs: n/a yet (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2531 | 0.0305 | 0.0000 | 0.0346 | 0.0000 |
| 3 | 0.0159 | 0.0176 | 0.4886 | 0.4130 | 0.5961 |
| 7 | 0.0132 | 0.0139 | 0.6190 | 0.5538 | 0.6922 |
