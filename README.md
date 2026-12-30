# Explainable Multi-Dataset Diabetes Prediction System

B.Tech final-year research project combining leak-free machine learning pipelines, multi-model ensembles/hybrids, Explainable AI (`SHAP`, `LIME`, `Anchors`, `CEM`), and a lightweight two-tab **Streamlit** web application.

## Datasets (Local / Google Drive Only — Excluded from Git)
1. **Pima Indians Diabetes Database** (`data/Pima Indians Diabetes Database.csv`) — `768` rows × `9` columns, binary clinical lab task (`0` = No Diabetes, `1` = Diabetes). Long UCI column names are standardized non-destructively in [`src/data_loader.py`](src/data_loader.py).
2. **CDC BRFSS 2015 Health Indicators** (`data/diabetes_012_health_indicators_BRFSS2015.csv`) — `253,680` raw rows (`229,781` after exact deduplication) × `22` columns, 3-class lifestyle survey task (`0` = No Diabetes, `1` = Prediabetes, `2` = Diabetes).

## Repository Structure
```text
Diabetes_Prediction_Project/
├── data/          # Raw CSVs (gitignored), audit_summary.json, and locked splits/
├── notebooks/     # Colab-first training & XAI notebooks
├── src/           # Modular loaders, leak-free pipelines, models, metrics, scripts
├── results/       # CSV metric tables & hyperparameter logs (tracked in Git)
├── figures/       # Publication-ready 300-DPI figures (tracked in Git)
├── models/        # Saved .joblib / .keras artifacts (gitignored; synced via Drive)
├── app/           # Lightweight two-tab Streamlit web application
├── GEMINI.md      # Mandatory project governance & zero-leakage rules
└── RESEARCH_LOG.md# Chronological dated experiment journal
```

## Research Progress & Phase Status

| Phase | Description | Status |
|---|---|---|
| **Phase 0 & 1** | Repo setup, governance rules (`GEMINI.md`), and lightweight data audit | **APPROVED** |
| **Phase 2** | Deduplication (`23,899` BRFSS exact dups removed), locked stratified splits (`data/splits/`), leak-free preprocessing pipelines (`RobustScaler`, zero-to-`NaN`, missingness flags), and automated zero-leakage checks | **APPROVED** |
| **Phase 3** | 6 supervised baselines (LR, SVM, KNN, DT, RF, Keras ANN) with standardized `RandomizedSearchCV` (`n_iter=12`, `random_state=42`), Pima imputation comparison (`median` selected), executed Colab notebook, CSV metric tables & 300-DPI figures | **APPROVED (Paused for Guide Review)** |
| **Phase 4** | Ensembles & hybrids (`XGBoost`, `LightGBM`, `HistGradientBoosting`, `SoftVoting`, `Stacking`, custom `ANN_GBDT_Hybrid`), threshold/multiplier optimization, locked Test evaluation + McNemar/bootstrap stats | **IN PROGRESS (Ready for Colab Run)** |
| **Phase 5** | Explainable AI (`SHAP`, `LIME`, `Anchors`, `CEM`) on stratified subsets & clinical case studies | Pending |
| **Phase 6** | Two-tab Streamlit web app (Tab 1: Clinical Lab / Pima; Tab 2: Lifestyle Screener / BRFSS) | Pending |

## Phase 3 Baseline Highlights (Locked Test Sets Untouched)
- **Pima (`5-Fold Stratified CV`, `n=614`, `median` imputer selected):**
  - Top `Macro-F1`: **RandomForest (`0.7501 ± 0.0600`)**
  - Top `ROC-AUC` / `PR-AUC`: **LogisticRegression (`0.8431` / `0.7442`, low std `±0.0349`)**
  - Top `Diabetes Recall`: **ANN (`0.7529`, `161/214` positive cases caught)**
- **CDC BRFSS 2015 (`Validation`, `n=34,467`, severe 82.7% / 2.0% / 15.3% skew):**
  - Top `Macro-F1`: **RandomForest (`0.4463`)** *(only `1.15%` Prediabetes Recall)*
  - Top `Balanced Acc` & `Prediabetes Recall`: **LogisticRegression (`0.4969` / `27.09%`)**
  - Top `Macro ROC-AUC` & `Class-1 PR-AUC`: **SVM (`0.7577` / `0.0348`)** *(calibration trap: `0.00%` Prediabetes Recall at default `argmax`)*
  - Full tables: [`results/`](results/) · 300-DPI figures: [`figures/`](figures/) · Executed notebook: [`notebooks/Phase3_Baselines_Colab.ipynb`](notebooks/Phase3_Baselines_Colab.ipynb)

## Key Governance Rules (see [`GEMINI.md`](GEMINI.md))
- **Zero Data Leakage:** Stratified splits happen *before* deduplicated-free preprocessing, scaling, imputation, or resampling. Every preprocessing step lives inside `sklearn` / `imblearn` Pipelines.
- **Reproducibility:** Global `random_state = 42`, locked SHA-256-verified splits under `data/splits/`, exact library versions logged.
- **Publishable Metrics:** Accuracy, Balanced Accuracy, Precision, Recall (per-class + macro/weighted), Macro-F1, Weighted-F1, ROC-AUC, PR-AUC (Average Precision), confusion matrices, and train/inference runtime.
- **Compute Strategy:** Heavy training & XAI run on **Google Colab** (saving heavy `.joblib`/`.keras` models to Google Drive); the local laptop runs lightweight audits, verification, and the final Streamlit app.

## Quick Local Verification
```bash
# Inspect datasets (no training)
python src/audit_data.py

# Verify locked splits & zero-leakage preprocessing pipelines
python -m src.verify_phase2

# Fast dry-run smoke test for Phase 3 (synthetic/sample rows, ~5 sec)
python -m src.run_phase3_baselines --dry-run
```
