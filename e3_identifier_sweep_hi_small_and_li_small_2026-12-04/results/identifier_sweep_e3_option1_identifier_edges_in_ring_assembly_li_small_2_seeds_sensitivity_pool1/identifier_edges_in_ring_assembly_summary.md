# E3 option 1: shared identifiers as edges in ring assembly (LI-Small)

Seeds 0, 1 · 37 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.730 ± 0.000 (27) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.662 ± 0.057 (24)** |
| 75% | 0.716 ± 0.019 (26) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.662 ± 0.057 (24)** |
| 50% | 0.595 ± 0.076 (22) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.689 ± 0.057 (26)** |
| 25% | 0.365 ± 0.096 (14) | 0.622 ± 0.076 (23) | 0.649 ± 0.038 (24) | **0.743 ± 0.057 (28)** |
| 10% | 0.041 ± 0.019 (2) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.716 ± 0.057 (26)** |
| 0% | 0.014 ± 0.019 (0) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.689 ± 0.019 (26)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.128 ± 0.018 / 168 | 0.113 ± 0.011 / 204 | 0.191 ± 0.020 / 120 / 0.305 ± 0.015 |
| 75% | 0.128 ± 0.018 / 168 | 0.113 ± 0.011 / 204 | 0.189 ± 0.024 / 122 / 0.311 ± 0.005 |
| 50% | 0.128 ± 0.018 / 168 | 0.115 ± 0.010 / 200 | 0.186 ± 0.027 / 130 / 0.336 ± 0.002 |
| 25% | 0.128 ± 0.018 / 168 | 0.116 ± 0.005 / 194 | 0.181 ± 0.022 / 144 / 0.392 ± 0.011 |
| 10% | 0.128 ± 0.018 / 168 | 0.112 ± 0.001 / 192 | 0.157 ± 0.018 / 160 / 0.438 ± 0.003 |
| 0% | 0.128 ± 0.018 / 168 | 0.113 ± 0.000 / 190 | 0.141 ± 0.000 / 170 / 0.466 ± 0.006 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 1.046 ± 0.119, 95% interval [0.828, 1.345] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [25, 10, 0]): 0.688 ± 0.006, 95% interval [0.554, 0.814] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.727 ± 0.000 / 0.886 ± 0.032 | 0.605 ± 0.037 / 0.658 ± 0.037 |
| 75% | 0.727 ± 0.000 / 0.886 ± 0.032 | 0.605 ± 0.037 / 0.658 ± 0.037 |
| 50% | 0.727 ± 0.000 / 0.886 ± 0.032 | 0.605 ± 0.037 / 0.684 ± 0.000 |
| 25% | 0.727 ± 0.000 / 0.864 ± 0.000 | 0.605 ± 0.037 / 0.763 ± 0.037 |
| 10% | 0.727 ± 0.000 / 0.795 ± 0.032 | 0.605 ± 0.037 / 0.684 ± 0.000 |
| 0% | 0.727 ± 0.000 / 0.773 ± 0.064 | 0.605 ± 0.037 / 0.658 ± 0.037 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.408 | 0.25 | 3.0 | 0.02 | 0.212 | 0.126 |
| 1 | 0.437 | 0.25 | 1.0 | 0.01 | 0.247 | 0.164 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
