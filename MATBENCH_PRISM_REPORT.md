# BW-MAT-PRISM: Composition-Only Benchmark Report on LBNL Matbench v0.1

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)
**Generated (UTC):** 2026-12-26T04:02:25Z
**Official Artifact SHA-256 (`results.json.gz`):** `b90292e2622e1037de98f6457fa97e6a09cb35d892051ff9f3e378bb3278f3c3`

## 1. Executive Summary

BW-MAT-PRISM is a strictly composition-only, zero-leakage ensemble benchmarked on all four composition-only tasks of the official Lawrence Berkeley National Laboratory (LBNL) Matbench v0.1 suite (`matbench_steels`, `matbench_expt_gap`, `matbench_expt_is_metal`, and `matbench_glass`) using the unmodified `matbench.MatbenchBenchmark` 5-fold cross-validation harness.

All descriptors are computed deterministically from raw chemical formulas (422 stateless composition, stoichiometric, valence, elemental, and metallurgical physics features) with zero external DFT lookups, zero non-commercial foundation model weights, and strictly inside-fold median imputation, scaling, feature selection, and inner-CV simplex weighting.

| Task | Type | N | Metric | BW-MAT-PRISM (5-Fold Mean +/- SD) | Best Single Arm | 5-Seed Shuffled Null (Fold 0) | Live Matbench #1 Ref |
| :--- | :--- | ---: | :--- | :---: | :---: | :---: | :--- |
| `matbench_steels` | regression | 312 | MAE (MPa) | **77.76 +/- 8.53** | TabICL2: 79.34 | 243.76 | Atomic-AffQRF (75.54) |
| `matbench_expt_gap` | regression | 4,604 | MAE (eV) | **0.3100 +/- 0.0219** | Hurdle_Prism: 0.3165 | 0.9397 | XStack (0.2773) |
| `matbench_expt_is_metal` | classification | 4,921 | ROC-AUC | **0.9796 +/- 0.0020** (BA 0.9284) | ExtraTrees_QRF: 0.9789 | 0.4929 | XStack (0.9850) |
| `matbench_glass` | classification | 5,680 | ROC-AUC | **0.9575 +/- 0.0075** (BA 0.8662) | ExtraTrees_QRF: 0.9572 | 0.5061 | MODNet (v0.1.12) (0.9899) |

![BW-MAT-PRISM Matbench v0.1 Dashboard](results/matbench_prism_dashboard.png)

## 2. Per-Task Ablations, Simplex Weights, and Paired Wilcoxon Tests

### `matbench_steels` (N=312, regression, elapsed 712.7s)

- **Official Matbench 5-Fold Score:** 77.76 +/- 8.53 (per fold: 87.75, 63.13, 74.95, 84.18, 78.80)
- **Shuffled-Target Null Control (5 seeds, Fold 0):** 243.76
- **Fold Integrity:** total train/test index overlap = `0`; exact string formula overlap across official splits = `0`

| Arm | 5-Fold Mean +/- SD | Mean Simplex Weight | Paired Abs-Error Wins / Ties / Losses (PRISM vs Arm) | Two-Sided Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: |
| `TabICL2` | 79.34 +/- 8.75 | 0.556 | 178 / 0 / 134 | 0.0370 |
| `MaternLaplacian_KRR` | 86.63 +/- 12.89 | 0.154 | 166 / 0 / 146 | 0.0203 |
| `CatBoost` | 88.72 +/- 11.43 | 0.001 | 166 / 0 / 146 | 0.0096 |
| `LightGBM` | 88.88 +/- 10.85 | 0.000 | 172 / 0 / 140 | 0.0048 |
| `XGBoost` | 95.82 +/- 11.76 | 0.000 | 187 / 0 / 125 | 1.98e-05 |
| `ExtraTrees_QRF` | 79.75 +/- 7.79 | 0.289 | 164 / 0 / 148 | 0.1744 |

### `matbench_expt_gap` (N=4,604, regression, elapsed 13146.4s)

- **Official Matbench 5-Fold Score:** 0.3100 +/- 0.0219 (per fold: 0.2961, 0.3033, 0.3521, 0.2902, 0.3082)
- **Shuffled-Target Null Control (5 seeds, Fold 0):** 0.9397
- **Fold Integrity:** total train/test index overlap = `0`; exact string formula overlap across official splits = `0`

| Arm | 5-Fold Mean +/- SD | Mean Simplex Weight | Paired Abs-Error Wins / Ties / Losses (PRISM vs Arm) | Two-Sided Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: |
| `TabICL2` | 0.3654 +/- 0.0232 | 0.000 | 3126 / 60 / 1418 | 1.41e-77 |
| `MaternLaplacian_KRR` | 0.3835 +/- 0.0233 | 0.000 | 2553 / 219 / 1832 | 7.44e-77 |
| `CatBoost` | 0.4104 +/- 0.0205 | 0.000 | 2698 / 196 / 1710 | 1.40e-101 |
| `LightGBM` | 0.3946 +/- 0.0178 | 0.000 | 2603 / 230 / 1771 | 4.33e-76 |
| `XGBoost` | 0.3736 +/- 0.0216 | 0.000 | 2620 / 239 / 1745 | 4.81e-69 |
| `ExtraTrees_QRF` | 0.3203 +/- 0.0189 | 0.348 | 2968 / 404 / 1232 | 3.42e-58 |
| `Hurdle_Prism` | 0.3165 +/- 0.0259 | 0.652 | 1448 / 404 / 2752 | 3.41e-17 |

### `matbench_expt_is_metal` (N=4,921, classification, elapsed 2820.8s)

- **Official Matbench 5-Fold Score:** 0.9796 +/- 0.0020 (per fold: 0.9815, 0.9781, 0.9789, 0.9824, 0.9770)
- **Balanced Accuracy (at p > 0.50):** 0.9284
- **Shuffled-Target Null Control (5 seeds, Fold 0):** 0.4929
- **Fold Integrity:** total train/test index overlap = `0`; exact string formula overlap across official splits = `0`

| Arm | 5-Fold Mean +/- SD | Mean Simplex Weight | Paired Brier Wins / Ties / Losses (PRISM vs Arm) | Two-Sided Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: |
| `TabICL2` | 0.9752 +/- 0.0037 | 0.150 | 3639 / 0 / 1282 | 3.83e-110 |
| `MaternLaplacian_KRR` | 0.9635 +/- 0.0029 | 0.006 | 4183 / 0 / 738 | 0.00e+00 |
| `CatBoost` | 0.9778 +/- 0.0024 | 0.124 | 2808 / 0 / 2113 | 0.4337 |
| `LightGBM` | 0.9782 +/- 0.0018 | 0.028 | 1105 / 0 / 3816 | 0.00e+00 |
| `XGBoost` | 0.9780 +/- 0.0023 | 0.244 | 1442 / 0 / 3479 | 2.86e-213 |
| `ExtraTrees_QRF` | 0.9789 +/- 0.0018 | 0.448 | 3084 / 0 / 1837 | 1.10e-192 |

### `matbench_glass` (N=5,680, classification, elapsed 5232.4s)

- **Official Matbench 5-Fold Score:** 0.9575 +/- 0.0075 (per fold: 0.9712, 0.9518, 0.9496, 0.9577, 0.9573)
- **Balanced Accuracy (at p > 0.50):** 0.8662
- **Shuffled-Target Null Control (5 seeds, Fold 0):** 0.5061
- **Fold Integrity:** total train/test index overlap = `0`; exact string formula overlap across official splits = `0`

| Arm | 5-Fold Mean +/- SD | Mean Simplex Weight | Paired Brier Wins / Ties / Losses (PRISM vs Arm) | Two-Sided Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: |
| `TabICL2` | 0.9506 +/- 0.0080 | 0.568 | 3502 / 0 / 2178 | 1.17e-47 |
| `MaternLaplacian_KRR` | 0.9055 +/- 0.0092 | 0.002 | 4820 / 0 / 860 | 0.00e+00 |
| `CatBoost` | 0.9500 +/- 0.0071 | 0.081 | 3687 / 0 / 1993 | 1.87e-27 |
| `LightGBM` | 0.9535 +/- 0.0070 | 0.039 | 1686 / 0 / 3994 | 5.70e-179 |
| `XGBoost` | 0.9530 +/- 0.0073 | 0.012 | 2371 / 0 / 3309 | 1.79e-63 |
| `ExtraTrees_QRF` | 0.9572 +/- 0.0072 | 0.297 | 2361 / 0 / 3319 | 0.2341 |

## 3. Leakage Audit, Verification, and Honest Limitations

- **Unmodified Evaluation Harness:** All predictions were recorded directly via `matbench.MatbenchBenchmark` and exported with `mb.to_file('results.json.gz')`.
- **Strict Classification Probability Compliance:** Continuous probabilities `P(target=True)` in `[0, 1]` are exported for `matbench_expt_is_metal` and `matbench_glass`, verified against the official upstream `scripts/test_submission.py` probability gate.
- **Zero External DFT Proxies:** No Materials Project DFT band gaps, formation energies, or crystal structures are queried or joined by formula.
- **Limitations:** BW-MAT-PRISM operates strictly on chemical composition and does not ingest crystal structures, so it does not cover the 9 structure-based Matbench tasks. Where duplicate polymorph compositions exist across official Matbench splits (for example in `matbench_expt_gap` or `matbench_glass`), composition-only models share an inherent Bayes error floor.
