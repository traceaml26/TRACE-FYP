# E3 option 1: shared identifiers as edges in ring assembly (HI-Small)

Seeds 0, 1, 2 · 135 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.795 ± 0.030 (107) | 0.795 ± 0.026 (107) | 0.805 ± 0.024 (109) | **0.768 ± 0.024 (104)** |
| 75% | 0.758 ± 0.021 (102) | 0.795 ± 0.026 (107) | 0.805 ± 0.024 (109) | **0.768 ± 0.024 (104)** |
| 50% | 0.595 ± 0.023 (80) | 0.795 ± 0.026 (107) | 0.805 ± 0.024 (109) | **0.770 ± 0.027 (104)** |
| 25% | 0.148 ± 0.032 (20) | 0.795 ± 0.026 (107) | 0.800 ± 0.020 (108) | **0.746 ± 0.049 (101)** |
| 10% | 0.025 ± 0.017 (3) | 0.795 ± 0.026 (107) | 0.795 ± 0.015 (107) | **0.748 ± 0.026 (101)** |
| 0% | 0.000 ± 0.000 (0) | 0.795 ± 0.026 (107) | 0.793 ± 0.015 (107) | **0.778 ± 0.027 (105)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.269 ± 0.012 / 303 | 0.274 ± 0.020 / 301 | 0.460 ± 0.035 / 170 / 0.624 ± 0.053 |
| 75% | 0.269 ± 0.012 / 303 | 0.274 ± 0.022 / 300 | 0.456 ± 0.034 / 171 / 0.619 ± 0.051 |
| 50% | 0.269 ± 0.012 / 303 | 0.279 ± 0.023 / 294 | 0.435 ± 0.030 / 180 / 0.614 ± 0.046 |
| 25% | 0.269 ± 0.012 / 303 | 0.282 ± 0.021 / 290 | 0.360 ± 0.027 / 208 / 0.650 ± 0.047 |
| 10% | 0.269 ± 0.012 / 303 | 0.288 ± 0.026 / 284 | 0.297 ± 0.019 / 253 / 0.701 ± 0.049 |
| 0% | 0.269 ± 0.012 / 303 | 0.290 ± 0.026 / 282 | 0.278 ± 0.011 / 283 / 0.727 ± 0.041 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 1.013 ± 0.020, 95% interval [0.942, 1.089] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [50, 25, 10, 0]): 0.676 ± 0.042, 95% interval [0.604, 0.749] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.833 ± 0.015 / 0.943 ± 0.008 | 0.795 ± 0.027 / 0.752 ± 0.018 |
| 75% | 0.833 ± 0.015 / 0.943 ± 0.008 | 0.795 ± 0.027 / 0.752 ± 0.018 |
| 50% | 0.833 ± 0.015 / 0.947 ± 0.013 | 0.795 ± 0.027 / 0.748 ± 0.024 |
| 25% | 0.833 ± 0.015 / 0.908 ± 0.035 | 0.795 ± 0.027 / 0.725 ± 0.044 |
| 10% | 0.833 ± 0.015 / 0.864 ± 0.008 | 0.795 ± 0.027 / 0.736 ± 0.029 |
| 0% | 0.833 ± 0.015 / 0.855 ± 0.000 | 0.795 ± 0.027 / 0.767 ± 0.031 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.562 | 0.25 | 10.0 | 0.01 | 0.433 | 0.283 |
| 1 | 0.465 | 1.0 | 10.0 | 0.02 | 0.401 | 0.267 |
| 2 | 0.600 | 0.5 | 10.0 | 0.02 | 0.382 | 0.256 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
