# GEMINI.md — Project Rules & Research Governance

> **Project:** Explainable Multi-Dataset Diabetes Prediction System & Two-Tab Streamlit Web App  
> **Target:** B.Tech Final-Year Research Project (Publishable Paper Standard)  
> **Lead Researcher:** User (explicit approval required before advancing past every phase)

---

## 1. Repository Structure

```text
Diabetes_Prediction_Project/
├── data/          # Raw CSV datasets (never overwrite raw files)
├── notebooks/     # Clean Google Colab notebooks (heavy training & XAI)
├── src/           # Modular, reusable Python scripts (audit, pipelines, models, XAI)
├── models/        # Saved pre-trained artifacts (.joblib, .keras, metadata JSON)
├── figures/       # Publication-ready 300-DPI figures (.png / optional .pdf)
├── app/           # Lightweight two-tab Streamlit web application
├── GEMINI.md      # Mandatory project rules (this file)
└── RESEARCH_LOG.md# Automatic dated experiment journal
```

### Datasets in `data/`
1. **`data/Pima Indians Diabetes Database.csv`** — Binary clinical laboratory dataset (`Outcome`: `0` = No Diabetes, `1` = Diabetes). *(Note: filename differs from generic `diabetes.csv`; always reference the exact filename via `src/` constants.)*
2. **`data/diabetes_012_health_indicators_BRFSS2015.csv`** — CDC BRFSS 2015 3-class lifestyle/survey dataset (`Diabetes_012`: `0` = No Diabetes, `1` = Prediabetes, `2` = Diabetes).

---

## 2. Mandatory Rule: Zero Data Leakage
1. **Split FIRST:** Perform stratified `Train / Validation / Test` splitting (and any deduplication decision affecting train-test overlap) **before** imputation, scaling, outlier clipping, feature selection, dimensionality reduction, or resampling (`SMOTE`, undersampling, ADASYN, etc.).
2. **Pipeline Encapsulation:** Wrap **every** preprocessing and resampling step inside `sklearn.pipeline.Pipeline` or `imblearn.pipeline.Pipeline`.
3. **Fit Scope:** Fit imputers, scalers, encoders, resamplers, and feature selectors **only** on training folds (never on validation or test data).
4. **Locked Test Set:** The final test split is touched **once** per model for final paper reporting. Hyperparameter tuning, class-weight tuning, and threshold optimization occur exclusively on training CV / validation sets.
5. **Cross-Dataset Separation:** Pima and BRFSS represent distinct populations and feature spaces; they are modeled and evaluated strictly independently.

---

## 3. Mandatory Rule: Dataset Guardrails

### A. Pima Indians Diabetes Database (Binary)
- Convert biologically **impossible `0` values** to `NaN` inside the preprocessing pipeline for:
  - `Glucose`
  - `BloodPressure`
  - `SkinThickness`
  - `Insulin`
  - `BMI`
- Preserve valid `0` values in `Pregnancies` (and verify no impossible negatives or formatting anomalies in `DiabetesPedigreeFunction`, `Age`, `Outcome`).
- Check and document missingness percentage per feature (especially `Insulin` and `SkinThickness`) before selecting imputation strategy (e.g., median vs. KNN/iterative imputer inside Pipeline, plus optional missingness indicator flags).
- Check for exact duplicate rows and document them.

### B. CDC BRFSS 2015 `diabetes_012` (3-Class)
- Severe 3-class imbalance (~84% Class 0 / ~2% Class 1 Prediabetes / ~14% Class 2 Diabetes):
  - Never rely on raw Accuracy alone.
  - Explicitly design training strategies so **Prediabetes (Class 1)** is meaningfully detected (e.g., class-weighted losses, balanced ensembles, inside-fold resampling, and validation-tuned probability thresholds/post-processing).
- Check, count, and report:
  - Exact duplicate rows (full-row duplicates).
  - Feature-only duplicate rows with **conflicting labels** (identical survey answers mapped to different `Diabetes_012` classes — irreversible Bayes error / label noise).
  - Document the chosen deduplication policy carefully, balancing survey representativeness against duplicate-driven train-test leakage.
- Verify all columns are numeric/encoded as expected and check value ranges for ordinal/continuous variables (`BMI`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`, `GenHlth`).

---

## 4. Mandatory Rule: Compute & Dependency Guardrails (Colab-First)
- **Hardware Reality:** Local laptop has basic specs; **all heavy model training, tuning, ensembles, and XAI run on Google Colab**. The local environment is reserved for lightweight audits, code editing, and running the fast Streamlit app from pre-trained artifacts.
- **Scalable BRFSS Models (~253k rows):**
  - Exact RBF-kernel `SVC` ($O(n^2)$–$O(n^3)$) and brute-force `KNN` over 253k rows will freeze/OOM Colab.
  - Use scalable, well-documented alternatives (e.g., `LinearSVC` / `SGDClassifier` with probability calibration, `Nystroem` kernel approximation + linear classifier, and/or stratified subsampling with exact documented sample size; `KNeighborsClassifier` with justified tree/metric/subsample or approximate nearest neighbors), and record training/inference times.
- **XAI Dependency Isolation:**
  - Isolate **`alibi`** (CEM & Anchors) cleanly from **`shap` / `lime`** and current `tensorflow`/`numpy`/`scikit-learn` stacks when dependency conflicts arise (dedicated Colab install cell or isolated venv + version pinning).
  - Run expensive XAI methods (especially CEM, Anchors, KernelSHAP) on **stratified subsets** and **representative patient case studies** (No Diabetes, Prediabetes, Diabetes, false negatives, borderline cases) rather than all 253k rows.
- **Streamlit App Constraint:**
  - Two-tab UI:
    - **Tab 1:** Clinical Lab Input (Pima model)
    - **Tab 2:** General Lifestyle Screener (BRFSS `diabetes_012` model)
  - Load pre-trained `.joblib` / `.keras` artifacts + precomputed lightweight explainer configs only. No model training on app startup.

---

## 5. Mandatory Rule: Publishable Paper Standards
- **Reproducibility:** Fix `random_state = 42` globally (Python `random`, `numpy`, `sklearn`, `imblearn`, `tensorflow`). Log exact library versions (`python`, `numpy`, `pandas`, `scikit-learn`, `imbalanced-learn`, `tensorflow`, `shap`, `lime`, `alibi`, etc.).
- **Mandatory Metrics (saved to CSV):**
  - Accuracy
  - Balanced Accuracy
  - Precision (Macro, Weighted, and Per-Class)
  - Recall / Sensitivity (Macro, Weighted, and Per-Class — critical for Diabetes & Prediabetes)
  - Macro-F1
  - Weighted-F1
  - ROC-AUC (Binary for Pima; One-vs-Rest Macro & Weighted for BRFSS)
  - PR-AUC / Average Precision (Binary for Pima; Macro, Weighted & Per-Class for BRFSS)
  - Plus: Confusion matrices, cross-validation mean ± std (where feasible), and train/inference runtime.
- **Model Scope:**
  - Supervised baselines: Logistic Regression, SVM, KNN, Decision Tree, Random Forest, ANN (Keras/MLP).
  - Ensembles & Hybrids: Voting, Stacking, Boosting/Bagging ensembles, and hybrid combinations of top-performing models.
  - XAI: SHAP, LIME, Anchors, and CEM (Contrastive Explanation Method).
- **Figures:** Save all plots at **300 DPI** inside `figures/` with readable fonts, clear axis labels, legends, and colorblind-friendly palettes.

---

## 6. Research Workflow & Phase-Gate Protocol
1. Progress **one small phase at a time** in plain, accessible English.
2. After **every** completed phase:
   - Append a structured, dated entry to `RESEARCH_LOG.md` containing:
     1. **What We Did & Why**
     2. **Exact Configuration**
     3. **Results Summary**
     4. **Edge Cases Handled**
     5. **Status: `[PENDING USER APPROVAL]`**
   - Summarize findings clearly and **STOP** to wait for explicit user approval before starting the next phase.
3. Update a phase status from `[PENDING USER APPROVAL]` to `[APPROVED]` only after the user confirms.
4. Keep claims strictly factual and backed by recorded metrics/outputs so the Lead Researcher can write the paper accurately in their own words.
