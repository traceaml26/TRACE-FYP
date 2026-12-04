# E3 option 1: shared identifiers as edges in ring assembly (HI-Small)

Seeds 0, 1, 2 · 135 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.795 ± 0.030 (107) | 0.795 ± 0.026 (107) | 0.775 ± 0.048 (105) | **0.768 ± 0.024 (104)** |
| 75% | 0.746 ± 0.019 (101) | 0.795 ± 0.026 (107) | 0.773 ± 0.048 (104) | **0.768 ± 0.024 (104)** |
| 50% | 0.583 ± 0.024 (79) | 0.795 ± 0.026 (107) | 0.775 ± 0.048 (105) | **0.770 ± 0.027 (104)** |
| 25% | 0.153 ± 0.028 (21) | 0.795 ± 0.026 (107) | 0.770 ± 0.044 (104) | **0.746 ± 0.049 (101)** |
| 10% | 0.030 ± 0.015 (4) | 0.795 ± 0.026 (107) | 0.770 ± 0.041 (104) | **0.751 ± 0.028 (101)** |
| 0% | 0.005 ± 0.009 (1) | 0.795 ± 0.026 (107) | 0.770 ± 0.041 (104) | **0.778 ± 0.027 (105)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.269 ± 0.012 / 303 | 0.271 ± 0.028 / 291 | 0.460 ± 0.035 / 170 / 0.624 ± 0.053 |
| 75% | 0.269 ± 0.012 / 303 | 0.267 ± 0.028 / 291 | 0.456 ± 0.034 / 171 / 0.619 ± 0.051 |
| 50% | 0.269 ± 0.012 / 303 | 0.276 ± 0.027 / 285 | 0.435 ± 0.030 / 180 / 0.614 ± 0.045 |
| 25% | 0.269 ± 0.012 / 303 | 0.278 ± 0.025 / 280 | 0.359 ± 0.026 / 208 / 0.650 ± 0.047 |
| 10% | 0.269 ± 0.012 / 303 | 0.285 ± 0.029 / 275 | 0.298 ± 0.017 / 254 / 0.701 ± 0.048 |
| 0% | 0.269 ± 0.012 / 303 | 0.288 ± 0.029 / 273 | 0.278 ± 0.011 / 282 / 0.726 ± 0.041 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 1.013 ± 0.020, 95% interval [0.942, 1.089] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [50, 25, 10, 0]): 0.679 ± 0.043, 95% interval [0.607, 0.752] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.833 ± 0.015 / 0.943 ± 0.008 | 0.795 ± 0.027 / 0.752 ± 0.018 |
| 75% | 0.833 ± 0.015 / 0.943 ± 0.008 | 0.795 ± 0.027 / 0.752 ± 0.018 |
| 50% | 0.833 ± 0.015 / 0.947 ± 0.013 | 0.795 ± 0.027 / 0.748 ± 0.024 |
| 25% | 0.833 ± 0.015 / 0.908 ± 0.035 | 0.795 ± 0.027 / 0.725 ± 0.044 |
| 10% | 0.833 ± 0.015 / 0.868 ± 0.013 | 0.795 ± 0.027 / 0.740 ± 0.029 |
| 0% | 0.833 ± 0.015 / 0.855 ± 0.000 | 0.795 ± 0.027 / 0.767 ± 0.031 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.562 | 0.25 | 10.0 | 0.01 | 0.433 | 0.283 |
| 1 | 0.465 | 1.0 | 10.0 | 0.02 | 0.401 | 0.267 |
| 2 | 0.600 | 0.5 | 10.0 | 0.02 | 0.382 | 0.256 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
