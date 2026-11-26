# Training progress

- Latest validation: epoch 11 (training at epoch 11).
- Val F1 best 0.6431 at epoch 11 (0 epochs since +0.005).
- Val PR-AUC best 0.5745 at epoch 11 (0 epochs since +0.005).
- Train loss change over last 24 epochs: n/a yet (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2531 | 0.0304 | 0.0000 | 0.0347 | 0.0000 |
| 3 | 0.0158 | 0.0174 | 0.4932 | 0.4265 | 0.5963 |
| 7 | 0.0131 | 0.0140 | 0.6238 | 0.5515 | 0.6982 |
| 11 | 0.0125 | 0.0136 | 0.6431 | 0.5745 | 0.7450 |
