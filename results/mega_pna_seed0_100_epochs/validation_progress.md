# Training progress

- Latest validation: epoch 43 (training at epoch 43).
- Val F1 best 0.6689 at epoch 39 (4 epochs since +0.005).
- Val PR-AUC best 0.6262 at epoch 43 (0 epochs since +0.005).
- Train loss change over last 24 epochs: +5.7% (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.1681 | 0.0332 | 0.0000 | 0.0197 | 0.0000 |
| 3 | 0.0165 | 0.0182 | 0.0000 | 0.2889 | 0.0000 |
| 7 | 0.0135 | 0.0141 | 0.6163 | 0.5516 | 0.7173 |
| 11 | 0.0125 | 0.0132 | 0.6237 | 0.5776 | 0.7112 |
| 15 | 0.0124 | 0.0130 | 0.6517 | 0.5923 | 0.7442 |
| 19 | 0.0121 | 0.0131 | 0.6470 | 0.5975 | 0.7472 |
| 23 | 0.0117 | 0.0127 | 0.6129 | 0.6003 | 0.6957 |
| 27 | 0.0118 | 0.0127 | 0.6330 | 0.6154 | 0.7156 |
| 31 | 0.0116 | 0.0129 | 0.5874 | 0.6162 | 0.6459 |
| 35 | 0.0112 | 0.0127 | 0.6482 | 0.6207 | 0.7428 |
| 39 | 0.0114 | 0.0126 | 0.6689 | 0.6168 | 0.7712 |
| 43 | 0.0115 | 0.0125 | 0.6496 | 0.6262 | 0.7258 |
