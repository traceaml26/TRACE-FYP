# Training progress

- Latest validation: epoch 3 (training at epoch 3).
- Val F1 best 0.0000 at epoch 0 (3 epochs since +0.005).
- Val PR-AUC best 0.0011 at epoch 0 (3 epochs since +0.005).
- Train loss change over last 24 epochs: n/a yet (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.4229 | 0.0568 | 0.0000 | 0.0011 | 0.0000 |
| 3 | 0.0359 | 0.0432 | 0.0000 | 0.0028 | 0.0000 |
