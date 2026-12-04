# E3 option 1: shared identifiers as edges in ring assembly (HI-Small)

Seeds 0, 1, 2 · 135 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.728 ± 0.091 (98) | 0.795 ± 0.026 (107) | 0.805 ± 0.024 (109) | **0.758 ± 0.041 (102)** |
| 75% | 0.664 ± 0.057 (90) | 0.795 ± 0.026 (107) | 0.802 ± 0.028 (108) | **0.758 ± 0.041 (102)** |
| 50% | 0.474 ± 0.044 (64) | 0.795 ± 0.026 (107) | 0.802 ± 0.028 (108) | **0.763 ± 0.039 (103)** |
| 25% | 0.084 ± 0.038 (11) | 0.795 ± 0.026 (107) | 0.795 ± 0.028 (107) | **0.751 ± 0.034 (101)** |
| 10% | 0.010 ± 0.011 (1) | 0.795 ± 0.026 (107) | 0.800 ± 0.027 (108) | **0.731 ± 0.043 (99)** |
| 0% | 0.005 ± 0.009 (1) | 0.795 ± 0.026 (107) | 0.790 ± 0.019 (107) | **0.758 ± 0.057 (102)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.269 ± 0.012 / 303 | 0.276 ± 0.022 / 300 | 0.455 ± 0.035 / 169 / 0.620 ± 0.055 |
| 75% | 0.269 ± 0.012 / 303 | 0.272 ± 0.026 / 301 | 0.449 ± 0.035 / 171 / 0.618 ± 0.056 |
| 50% | 0.269 ± 0.012 / 303 | 0.280 ± 0.022 / 295 | 0.432 ± 0.034 / 179 / 0.615 ± 0.050 |
| 25% | 0.269 ± 0.012 / 303 | 0.282 ± 0.022 / 287 | 0.359 ± 0.032 / 211 / 0.653 ± 0.041 |
| 10% | 0.269 ± 0.012 / 303 | 0.292 ± 0.026 / 282 | 0.285 ± 0.015 / 256 / 0.705 ± 0.042 |
| 0% | 0.269 ± 0.012 / 303 | 0.288 ± 0.027 / 281 | 0.273 ± 0.007 / 279 / 0.726 ± 0.042 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 0.999 ± 0.026, 95% interval [0.933, 1.066] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [75, 50, 25, 10, 0]): 0.662 ± 0.056, 95% interval [0.586, 0.740] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.833 ± 0.015 / 0.934 ± 0.013 | 0.795 ± 0.027 / 0.740 ± 0.037 |
| 75% | 0.833 ± 0.015 / 0.934 ± 0.013 | 0.795 ± 0.027 / 0.740 ± 0.037 |
| 50% | 0.833 ± 0.015 / 0.943 ± 0.015 | 0.795 ± 0.027 / 0.740 ± 0.037 |
| 25% | 0.833 ± 0.015 / 0.917 ± 0.008 | 0.795 ± 0.027 / 0.729 ± 0.037 |
| 10% | 0.833 ± 0.015 / 0.851 ± 0.020 | 0.795 ± 0.027 / 0.709 ± 0.040 |
| 0% | 0.833 ± 0.015 / 0.846 ± 0.015 | 0.795 ± 0.027 / 0.740 ± 0.064 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.562 | 0.25 | 10.0 | 0.01 | 0.428 | 0.283 |
| 1 | 0.465 | 0.25 | 10.0 | 0.005 | 0.393 | 0.267 |
| 2 | 0.600 | 0.5 | 10.0 | 0.02 | 0.378 | 0.256 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
