# BW-MAT-PRISM

**Strictly Inside-Fold Composition-Only Multi-Paradigm Ensemble for LBNL Matbench v0.1**

Author: Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))

## Official 5-Fold Matbench v0.1 Results

All four official composition-only tasks were executed once end-to-end using the unmodified `matbench.MatbenchBenchmark` 5-fold cross-validation harness (`results/results.json.gz`), with zero external DFT lookups, zero crystal structure inputs, zero non-commercial foundation model weights, and continuous probability predictions `P(target=True)` in `[0, 1]` passing the official Matbench probability ROC-AUC gate.

| Task | Type | N | Primary Metric | BW-MAT-PRISM (5-Fold Mean +/- SD) | 5-Seed Shuffled Null (Fold 0) | Best Single Arm |
| :--- | :--- | ---: | :--- | :---: | :---: | :--- |
| `matbench_steels` | regression | 312 | MAE (MPa) | **77.7617 +/- 8.5346** | 243.7583 | TabICL2 (79.34) |
| `matbench_expt_gap` | regression | 4,604 | MAE (eV) | **0.3100 +/- 0.0219** | 0.9397 | Hurdle_Prism (0.3165) |
| `matbench_expt_is_metal` | classification | 4,921 | ROC-AUC | **0.9796 +/- 0.0020** (BA 0.9284) | 0.4929 | ExtraTrees_QRF (0.9789) |
| `matbench_glass` | classification | 5,680 | ROC-AUC | **0.9575 +/- 0.0075** (BA 0.8662) | 0.5061 | ExtraTrees_QRF (0.9572) |

![BW-MAT-PRISM Matbench v0.1 Dashboard](results/matbench_prism_dashboard.png)

## Architecture

1. **422 Stateless Formula & Physics Descriptors (`mat_prism_featurizer.py`):** Matminer (`ElementProperty("magpie")`, `Stoichiometry`, `ValenceOrbital`, `BandCenter`, `TMetalFraction`, `ElementFraction`) fused with deterministic metallurgical and electronic descriptors (mixing entropy, Hume-Rothery atomic-size mismatch, Pauling electronegativity pairwise spreads, valence electron concentration, dominant-solvent solute shifts, and log-scaled minor alloying fractions). Verified `0.0` single-row vs batch drift.
2. **Strictly Inside-Fold Preprocessing & Feature Ranking:** Variance filtering, median imputation, Rank-Gaussian scaling, and non-linear `ExtraTrees` + rank-correlation feature ranking are fit exclusively on each fold's training rows.
3. **Permissive Multi-Paradigm Base Arms (`run_bw_mat_prism.py`):**
   - `TabICL2` (BSD-3-Clause in-context tabular foundation model)
   - `MaternLaplacian_KRR` (multi-scale ARD Matern-3/2 + Laplacian kernel ridge with exact analytical LOO-CV / Nystrom logistic)
   - `ExtraTrees_QRF` (multi-config tree-level median/mean quantile forest)
   - `CatBoost` (MAE / Logloss, Apache-2.0)
   - `LightGBM` (L1 MAE / Logloss, MIT)
   - `XGBoost` (L1 MAE / Logloss, Apache-2.0)
   - `Hurdle_Prism` (Bayes-optimal zero-inflated hurdle model activated automatically inside-fold when >20% of training labels equal `0.0`, i.e., `matbench_expt_gap`)
4. **Inner 3-Fold OOF Simplex Gating:** Non-negative simplex weights are learned strictly on inner 3-fold OOF predictions inside each outer training fold (zero outer test peeking).

## Quick Verification (No Retraining Required)

```bash
pip install -r requirements.txt
pytest -v test_matbench_op16.py
```

## Full Reproduction

```bash
python run_bw_mat_prism.py
python generate_matbench_report_and_plots.py
```

See [MATBENCH_PRISM_REPORT.md](MATBENCH_PRISM_REPORT.md) for complete per-fold metrics, simplex weights, paired Wilcoxon tests, and limitations.
