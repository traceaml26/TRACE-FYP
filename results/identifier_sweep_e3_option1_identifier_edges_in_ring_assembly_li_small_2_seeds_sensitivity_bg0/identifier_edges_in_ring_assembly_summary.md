# E3 option 1: shared identifiers as edges in ring assembly (LI-Small)

Seeds 0, 1 · 37 true test rings · mean ± sd over seeds · theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.

## Ring recall on test rings (count = mean rings found)

| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |
| --- | --- | --- | --- | --- |
| 100% | 0.716 ± 0.019 (26) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.703 ± 0.076 (26)** |
| 75% | 0.662 ± 0.019 (24) | 0.622 ± 0.076 (23) | 0.662 ± 0.057 (24) | **0.757 ± 0.076 (28)** |
| 50% | 0.459 ± 0.076 (17) | 0.622 ± 0.076 (23) | 0.635 ± 0.019 (24) | **0.757 ± 0.038 (28)** |
| 25% | 0.230 ± 0.019 (8) | 0.622 ± 0.076 (23) | 0.635 ± 0.019 (24) | **0.716 ± 0.057 (26)** |
| 10% | 0.014 ± 0.019 (0) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.716 ± 0.057 (26)** |
| 0% | 0.000 ± 0.000 (0) | 0.622 ± 0.076 (23) | 0.622 ± 0.000 (23) | **0.689 ± 0.019 (26)** |

## Ring precision and size of the case list

| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |
| --- | --- | --- | --- |
| 100% | 0.128 ± 0.018 / 168 | 0.109 ± 0.004 / 212 | 0.198 ± 0.014 / 124 / 0.330 ± 0.029 |
| 75% | 0.128 ± 0.018 / 168 | 0.109 ± 0.004 / 212 | 0.204 ± 0.005 / 130 / 0.344 ± 0.049 |
| 50% | 0.128 ± 0.018 / 168 | 0.106 ± 0.003 / 208 | 0.189 ± 0.002 / 140 / 0.384 ± 0.029 |
| 25% | 0.128 ± 0.018 / 168 | 0.109 ± 0.004 / 202 | 0.166 ± 0.013 / 150 / 0.418 ± 0.020 |
| 10% | 0.128 ± 0.018 / 168 | 0.108 ± 0.006 / 200 | 0.154 ± 0.017 / 162 / 0.446 ± 0.001 |
| 0% | 0.128 ± 0.018 / 168 | 0.109 ± 0.006 / 198 | 0.141 ± 0.000 / 170 / 0.466 ± 0.006 |

## Targets (option 1)

- Target 1, recall at 0% ÷ at 100%: 0.988 ± 0.135, 95% interval [0.784, 1.241] (pass if ≥ 0.70).
- Target 2, share of B2-missed rings found (levels [50, 25, 10, 0]): 0.679 ± 0.000, 95% interval [0.542, 0.812] (pass if ≥ 0.30).

## Extra views: ring recall

| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |
| --- | --- | --- |
| 100% | 0.727 ± 0.000 / 0.886 ± 0.032 | 0.605 ± 0.037 / 0.711 ± 0.037 |
| 75% | 0.727 ± 0.000 / 0.886 ± 0.032 | 0.605 ± 0.037 / 0.763 ± 0.037 |
| 50% | 0.727 ± 0.000 / 0.864 ± 0.000 | 0.605 ± 0.037 / 0.763 ± 0.037 |
| 25% | 0.727 ± 0.000 / 0.864 ± 0.000 | 0.605 ± 0.037 / 0.737 ± 0.000 |
| 10% | 0.727 ± 0.000 / 0.795 ± 0.032 | 0.605 ± 0.037 / 0.684 ± 0.000 |
| 0% | 0.727 ± 0.000 / 0.773 ± 0.064 | 0.605 ± 0.037 / 0.658 ± 0.037 |

## Chosen on validation

| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | val ring F1 (chosen) | val ring F1 (GNN-alone setting) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.408 | 0.5 | 1.0 | 0.02 | 0.212 | 0.126 |
| 1 | 0.437 | 0.5 | 1.0 | 0.01 | 0.245 | 0.164 |

Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed).
