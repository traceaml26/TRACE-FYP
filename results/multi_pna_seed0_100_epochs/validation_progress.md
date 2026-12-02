# Training progress

- Latest validation: epoch 7 (training at epoch 7).
- Val F1 best 0.0000 at epoch 0 (7 epochs since +0.005).
- Val PR-AUC best 0.0138 at epoch 7 (0 epochs since +0.005).
- Train loss change over last 24 epochs: n/a yet (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.4372 | 0.0560 | 0.0000 | 0.0011 | 0.0000 |
| 3 | 0.0391 | 0.0446 | 0.0000 | 0.0027 | 0.0000 |
| 7 | 0.0278 | 0.0321 | 0.0000 | 0.0138 | 0.0000 |
