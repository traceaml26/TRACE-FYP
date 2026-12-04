# E3 option 1: shared identifiers as edges in ring assembly (LI-Small)

Seeds 0, 1 · 37 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.649 ± 0.000 (24) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.716 ± 0.057 (26)** |
| 75% | 0.595 ± 0.000 (22) | 0.622 ± 0.076 (23) | 0.635 ± 0.019 (24) | **0.716 ± 0.057 (26)** |
| 50% | 0.378 ± 0.115 (14) | 0.622 ± 0.076 (23) | 0.635 ± 0.019 (24) | **0.716 ± 0.057 (26)** |
| 25% | 0.135 ± 0.076 (5) | 0.622 ± 0.076 (23) | 0.635 ± 0.019 (24) | **0.730 ± 0.038 (27)** |
| 10% | 0.027 ± 0.000 (1) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.689 ± 0.019 (26)** |
| 0% | 0.014 ± 0.019 (0) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.689 ± 0.019 (26)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.128 ± 0.018 / 168 | 0.108 ± 0.004 / 214 | 0.200 ± 0.011 / 125 / 0.320 ± 0.022 |
| 75% | 0.128 ± 0.018 / 168 | 0.104 ± 0.002 / 211 | 0.195 ± 0.003 / 128 / 0.337 ± 0.044 |
| 50% | 0.128 ± 0.018 / 168 | 0.106 ± 0.003 / 208 | 0.180 ± 0.004 / 139 / 0.369 ± 0.054 |
| 25% | 0.128 ± 0.018 / 168 | 0.109 ± 0.004 / 203 | 0.169 ± 0.005 / 151 / 0.418 ± 0.026 |
| 10% | 0.128 ± 0.018 / 168 | 0.108 ± 0.006 / 200 | 0.146 ± 0.008 / 164 / 0.455 ± 0.004 |
| 0% | 0.128 ± 0.018 / 168 | 0.108 ± 0.006 / 199 | 0.140 ± 0.001 / 171 / 0.467 ± 0.004 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 0.966 ± 0.104, 95% interval [0.776, 1.201] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [75, 50, 25, 10, 0]): 0.637 ± 0.035, 95% interval [0.503, 0.782] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.727 ± 0.000 / 0.909 ± 0.064 | 0.605 ± 0.037 / 0.711 ± 0.037 |
| 75% | 0.727 ± 0.000 / 0.864 ± 0.064 | 0.605 ± 0.037 / 0.684 ± 0.074 |
| 50% | 0.727 ± 0.000 / 0.864 ± 0.064 | 0.605 ± 0.037 / 0.658 ± 0.037 |
| 25% | 0.727 ± 0.000 / 0.818 ± 0.000 | 0.605 ± 0.037 / 0.684 ± 0.000 |
| 10% | 0.727 ± 0.000 / 0.795 ± 0.032 | 0.605 ± 0.037 / 0.658 ± 0.037 |
| 0% | 0.727 ± 0.000 / 0.773 ± 0.064 | 0.605 ± 0.037 / 0.658 ± 0.037 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.408 | 0.5 | 1.0 | 0.02 | 0.203 | 0.126 |
| 1 | 0.437 | 0.25 | 3.0 | 0.02 | 0.236 | 0.164 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
