# Training progress

- Latest validation: epoch 27 (training at epoch 27).
- Val F1 best 0.6689 at epoch 27 (0 epochs since +0.005).
- Val PR-AUC best 0.6060 at epoch 15 (12 epochs since +0.005).
- Train loss change over last 24 epochs: +85.0% (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2531 | 0.0305 | 0.0000 | 0.0346 | 0.0000 |
| 3 | 0.0159 | 0.0176 | 0.4886 | 0.4130 | 0.5961 |
| 7 | 0.0132 | 0.0139 | 0.6190 | 0.5538 | 0.6922 |
| 11 | 0.0126 | 0.0135 | 0.6442 | 0.5713 | 0.7454 |
| 15 | 0.0126 | 0.0130 | 0.5905 | 0.6060 | 0.6648 |
| 19 | 0.0123 | 0.0131 | 0.6133 | 0.5946 | 0.6963 |
| 23 | 0.0120 | 0.0129 | 0.5997 | 0.5991 | 0.6823 |
| 27 | 0.0117 | 0.0130 | 0.6689 | 0.6082 | 0.7604 |
