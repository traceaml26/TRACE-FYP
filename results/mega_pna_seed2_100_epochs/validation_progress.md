# Training progress

- Latest validation: epoch 43 (training at epoch 43).
- Val F1 best 0.6620 at epoch 35 (8 epochs since +0.005).
- Val PR-AUC best 0.6210 at epoch 39 (4 epochs since +0.005).
- Train loss change over last 24 epochs: +5.1% (flat if under 1%).
- Rule: stop after 24 stalled epochs, never before epoch 40.
- EARLY_STOP: no

| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.1347 | 0.0326 | 0.0000 | 0.0241 | 0.0000 |
| 3 | 0.0154 | 0.0164 | 0.5031 | 0.4571 | 0.5980 |
| 7 | 0.0127 | 0.0142 | 0.4733 | 0.5408 | 0.5182 |
| 11 | 0.0125 | 0.0138 | 0.5825 | 0.5643 | 0.6635 |
| 15 | 0.0122 | 0.0130 | 0.6240 | 0.5836 | 0.7000 |
| 19 | 0.0120 | 0.0126 | 0.6225 | 0.5969 | 0.6948 |
| 23 | 0.0119 | 0.0128 | 0.6275 | 0.5944 | 0.7143 |
| 27 | 0.0118 | 0.0128 | 0.6169 | 0.6000 | 0.6892 |
| 31 | 0.0114 | 0.0125 | 0.6342 | 0.6154 | 0.7153 |
| 35 | 0.0113 | 0.0124 | 0.6620 | 0.6153 | 0.7435 |
| 39 | 0.0113 | 0.0124 | 0.6481 | 0.6210 | 0.7258 |
| 43 | 0.0117 | 0.0126 | 0.6620 | 0.6240 | 0.7403 |
