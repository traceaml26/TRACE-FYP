# E3 option 1: shared identifiers as edges in ring assembly (HI-Small)

Seeds 0, 1, 2 · 135 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.830 ± 0.000 (112) | 0.795 ± 0.026 (107) | 0.822 ± 0.007 (111) | **0.760 ± 0.019 (103)** |
| 75% | 0.815 ± 0.007 (110) | 0.795 ± 0.026 (107) | 0.820 ± 0.004 (111) | **0.760 ± 0.019 (103)** |
| 50% | 0.674 ± 0.022 (91) | 0.795 ± 0.026 (107) | 0.805 ± 0.024 (109) | **0.760 ± 0.019 (103)** |
| 25% | 0.358 ± 0.030 (48) | 0.795 ± 0.026 (107) | 0.802 ± 0.021 (108) | **0.751 ± 0.041 (101)** |
| 10% | 0.049 ± 0.037 (7) | 0.795 ± 0.026 (107) | 0.800 ± 0.022 (108) | **0.741 ± 0.027 (100)** |
| 0% | 0.005 ± 0.009 (1) | 0.795 ± 0.026 (107) | 0.793 ± 0.015 (107) | **0.758 ± 0.011 (102)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.269 ± 0.012 / 303 | 0.276 ± 0.022 / 302 | 0.457 ± 0.041 / 169 / 0.623 ± 0.054 |
| 75% | 0.269 ± 0.012 / 303 | 0.273 ± 0.023 / 301 | 0.457 ± 0.041 / 169 / 0.623 ± 0.053 |
| 50% | 0.269 ± 0.012 / 303 | 0.278 ± 0.024 / 295 | 0.440 ± 0.035 / 175 / 0.616 ± 0.049 |
| 25% | 0.269 ± 0.012 / 303 | 0.284 ± 0.020 / 291 | 0.377 ± 0.019 / 200 / 0.638 ± 0.057 |
| 10% | 0.269 ± 0.012 / 303 | 0.290 ± 0.027 / 284 | 0.303 ± 0.016 / 244 / 0.694 ± 0.052 |
| 0% | 0.269 ± 0.012 / 303 | 0.288 ± 0.027 / 282 | 0.272 ± 0.020 / 280 / 0.725 ± 0.043 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 0.997 ± 0.021, 95% interval [0.932, 1.065] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [25, 10, 0]): 0.705 ± 0.042, 95% interval [0.633, 0.776] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.833 ± 0.015 / 0.934 ± 0.013 | 0.795 ± 0.027 / 0.744 ± 0.012 |
| 75% | 0.833 ± 0.015 / 0.934 ± 0.013 | 0.795 ± 0.027 / 0.744 ± 0.012 |
| 50% | 0.833 ± 0.015 / 0.934 ± 0.013 | 0.795 ± 0.027 / 0.740 ± 0.018 |
| 25% | 0.833 ± 0.015 / 0.917 ± 0.020 | 0.795 ± 0.027 / 0.725 ± 0.044 |
| 10% | 0.833 ± 0.015 / 0.864 ± 0.008 | 0.795 ± 0.027 / 0.721 ± 0.042 |
| 0% | 0.833 ± 0.015 / 0.846 ± 0.015 | 0.795 ± 0.027 / 0.736 ± 0.024 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.562 | 0.25 | 10.0 | 0.01 | 0.440 | 0.283 |
| 1 | 0.465 | 1.0 | 10.0 | 0.02 | 0.412 | 0.267 |
| 2 | 0.600 | 0.5 | 10.0 | 0.005 | 0.390 | 0.256 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
