# RESEARCH_LOG.md — Automatic Experiment Journal

> Structured, chronological record of every completed phase for reproducible research and paper drafting.  
> Every entry ends with `Status: [PENDING USER APPROVAL]` until explicitly approved by the Lead Researcher.

---

## 2026-12-27 — Phase 0 (Repository Setup) & Phase 1 (Lightweight Data Audit)

### 1. What We Did & Why
- Initialized the clean project directory layout (`data/`, `notebooks/`, `src/`, `models/`, `figures/`, `app/`), added `.gitkeep` placeholders and a `.gitignore` (excluding raw CSVs and heavy binary model files from Git history while tracking code, rules, audit summaries, and logs).
- Moved both raw datasets into `data/` without modifying their contents or filenames.
- Initialized a local Git repository (`git init`) to track project history and reproducibility.
- Created `GEMINI.md` to enforce zero data leakage, dataset-specific guardrails, Colab-first compute/dependency isolation, and publishable-paper metric/figure standards.
- Created and executed `src/audit_data.py` to inspect both datasets before any splitting, preprocessing, or model training.

### 2. Exact Configuration
- **Random Seed Policy:** `random_state = 42` established in `GEMINI.md` (no stochastic operations executed in this phase).
- **Splitting / Preprocessing / Models:** None (audit-only phase; raw files untouched).
- **Environment Versions:**
  - Python: `3.13.2`
  - pandas: `2.3.3`
  - numpy: `2.4.2`
  - Git: `2.49.0.windows.1`
- **Audit Script & Output:**
  - Script: `src/audit_data.py`
  - Structured JSON output: `data/audit_summary.json`

### 3. Results Summary

#### A. Pima Indians Diabetes Database (`data/Pima Indians Diabetes Database.csv`)
- **Shape & Memory:** `768` rows × `9` columns (`0.0529 MB`), `0` explicit `NaN` values, `0` negative values.
- **Exact Raw Columns (UCI long headers):**
  - `Number of times pregnant` → mapped to `Pregnancies`
  - `Plasma glucose concentration a 2 hours in an oral glucose tolerance test` → mapped to `Glucose`
  - `Diastolic blood pressure (mm Hg)` → mapped to `BloodPressure`
  - `Triceps skin fold thickness (mm)` → mapped to `SkinThickness`
  - `2-Hour serum insulin (mu U/ml)` → mapped to `Insulin`
  - `Body mass index (weight in kg/(height in m)^2)` → mapped to `BMI`
  - `Diabetes pedigree function` → mapped to `DiabetesPedigreeFunction`
  - `Age (years)` → mapped to `Age`
  - `Class variable (0 or 1)` → mapped to `Outcome`
- **Class Distribution (`Outcome`):**
  - Class `0` (No Diabetes): `500` (`65.10%`)
  - Class `1` (Diabetes): `268` (`34.90%`)
- **Duplicates:** `0` exact duplicate rows, `0` feature-only duplicates, `0` conflicting-label profiles.
- **Zero-Value Audit:**

| Feature | Zero Count | % of Rows | Classification | Class 0 Zeros (%) | Class 1 Zeros (%) |
|---|---:|---:|---|---:|---:|
| `Pregnancies` | 111 | 14.45% | Valid `0` | — | — |
| `Glucose` | 5 | 0.65% | **Impossible → `NaN`** | 3 (0.60%) | 2 (0.75%) |
| `BloodPressure` | 35 | 4.56% | **Impossible → `NaN`** | 19 (3.80%) | 16 (5.97%) |
| `SkinThickness` | 227 | 29.56% | **Impossible → `NaN`** | 139 (27.80%) | 88 (32.84%) |
| `Insulin` | 374 | 48.70% | **Impossible → `NaN`** | 236 (47.20%) | 138 (51.49%) |
| `BMI` | 11 | 1.43% | **Impossible → `NaN`** | 9 (1.80%) | 2 (0.75%) |
| `DiabetesPedigreeFunction` | 0 | 0.00% | Valid | — | — |
| `Age` | 0 | 0.00% | Valid | — | — |

- **Missingness Overlap:** `376` rows (`48.96%`) have ≥1 impossible zero; dropping them would discard nearly half the dataset and leave only `392` rows. (Histogram of impossible zeros per row: `0`→392, `1`→142, `2`→199, `3`→28, `4`→7.)
- **Notable Extremes (IQR outlier flags):** `Insulin` max `846.0` (34 outliers), `SkinThickness` max `99.0` (1 outlier), `BMI` max `67.1` (19 outliers), `BloodPressure` max `122.0` (45 outliers including 35 zeros), `DiabetesPedigreeFunction` max `2.42` (29 outliers), `Age` range `21–81`.

#### B. CDC BRFSS 2015 Health Indicators (`data/diabetes_012_health_indicators_BRFSS2015.csv`)
- **Shape & Memory:** `253,680` rows × `22` columns (`42.58 MB`), `0` explicit `NaN` values, all columns stored as `float64` containing whole-number values.
- **Columns (22):** `Diabetes_012` (target), 14 binary features (`HighBP`, `HighChol`, `CholCheck`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `DiffWalk`, `Sex`), and 7 ordinal/continuous features (`BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`).
- **Class Distribution — Raw vs. Exact Deduplicated:**

| Class (`Diabetes_012`) | Raw Count | Raw % | After Exact Dedup | Dedup % | Exact Dup Extra Rows (% of Raw Class) |
|---|---:|---:|---:|---:|---:|
| `0` (No Diabetes) | 213,703 | 84.24% | 190,055 | 82.71% | 23,648 (11.07%) |
| `1` (Prediabetes) | 4,631 | 1.83% | 4,629 | 2.01% | 2 (0.04%) |
| `2` (Diabetes) | 35,346 | 13.93% | 35,097 | 15.27% | 249 (0.70%) |
| **Total** | **253,680** | **100.00%** | **229,781** | **100.00%** | **23,899 (9.42%)** |

- **Feature-Only Duplicate & Label-Conflict Analysis:**
  - Exact duplicate rows (`keep="first"` extra): **`23,899`** (`35,086` total rows involved in exact duplicate groups).
  - Feature-only duplicate rows (`keep="first"` extra, ignoring target): **`25,772`** (`38,000` total rows involved).
  - **Conflicting-label feature profiles:** **`1,834` unique survey profiles** (`6,120` total rows) have identical answers across all 21 features yet different `Diabetes_012` labels:
    - `(0, 2)`: 1,497 profiles
    - `(0, 1)`: 268 profiles
    - `(0, 1, 2)`: 39 profiles
    - `(1, 2)`: 30 profiles
- **Value Range Checks:** All bounded survey scales (`MentHlth` 0–30, `PhysHlth` 0–30, `GenHlth` 1–5, `Age` 1–13, `Education` 1–6, `Income` 1–8) had `0` out-of-range values. `BMI` ranged from `12.0` to `98.0` (`0` rows `<12`, `805` rows `>60`, `279` rows `>80`).
- **Figures Saved:** None (audit-only phase).

### 4. Edge Cases Handled (and Open Decisions for Phase 2)
- **Handled in Phase 1:**
  - **Filename mismatch:** Pima file is named `Pima Indians Diabetes Database.csv` (not `diabetes.csv`). Kept raw filename untouched and recorded canonical path in `GEMINI.md` and `src/audit_data.py`.
  - **Column-name mismatch:** Pima CSV uses long UCI descriptive headers rather than short Kaggle names. Applied an explicit non-destructive rename map (`PIMA_COLUMN_MAP`) in `src/audit_data.py`.
  - **Non-destructive auditing:** Zero modifications made to raw CSV files; no models trained.
- **Open Decisions Required Before Phase 2 (Preprocessing & Splitting):**
  1. **Pima imputation strategy:** `Insulin` is missing (`0`) in 48.70% of rows and `SkinThickness` in 29.56%. Should we compare median imputation vs. KNN/Iterative imputation inside the pipeline (and optionally add binary missingness-indicator flags)?
  2. **Pima extreme values:** Decide whether to keep raw physiological extremes (`Insulin=846`, `SkinThickness=99`, `BMI=67.1`), use `RobustScaler` / log-transform, or clip only inside training folds.
  3. **BRFSS duplicate policy:** Because `23,899` exact duplicate rows (`9.42%`) exist — disproportionately in Class `0` (11.07%) vs. Class `1` (0.04%) and Class `2` (0.70%) — keeping them risks train-test leakage and artificially inflates metrics on majority Class `0`, while removing exact duplicates leaves `229,781` rows and barely touches Prediabetes (`4,631 → 4,629`). Also decide whether to keep the `1,834` conflicting-label profiles as realistic survey noise (never deleting from the test set) or run a documented sensitivity analysis.
  4. **BRFSS extreme `BMI` values:** `805` rows have `BMI > 60` (`279` rows `> 80`, max `98.0`) — confirm whether to retain them with `RobustScaler` / quantile clipping fit on training data only, or keep unclipped.
  5. **Train / Validation / Test split ratios:** Confirm stratified split ratio (recommended: `70% Train / 15% Validation / 15% Test`, or `60% / 20% / 20%` for Pima given its small `768`-row size where CV on Train is essential).

**Status: `[APPROVED]`** *(Approved by Lead Researcher on 2026-12-27)*

## 2026-12-27 — Phase 2 (Locked Stratified Splits & Leak-Free Preprocessing Pipelines)

### 1. What We Did & Why
- Built a centralized configuration module (`src/config.py`) and standardized, non-destructive dataset loaders (`src/data_loader.py`) so all scripts and Colab notebooks share one source of truth for file paths, column names, split ratios, and `random_state = 42`.
- Standardized Pima's long UCI column headers to canonical short names (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`, `Outcome`) inside `src/data_loader.py` without altering the raw CSV.
- Removed the `23,899` exact full-row duplicate records in CDC BRFSS 2015 **before** splitting (`253,680 → 229,781` rows). **Justification:** Exact duplicates were heavily skewed toward Class `0` (11.07% vs. 0.04% in Class `1` and 0.70% in Class `2`). Leaving them in allows identical rows to span train, validation, and test sets — causing silent train-test leakage and inflating majority-class metrics — while deduplicating removes only `2` Prediabetes records (`4,631 → 4,629`). All `1,834` conflicting-label feature profiles (`6,120` rows) were retained as realistic survey noise / Bayes error.
- Built modular, leak-free scikit-learn preprocessing pipelines (`src/preprocessing.py`) that encapsulate every zero-to-`NaN` rule, missingness flag, imputer, and `RobustScaler` inside `Pipeline` / `ColumnTransformer` objects fit exclusively on training folds.
- Generated and locked exact stratified split indices/manifests under `data/splits/` (`src/build_splits.py`) and verified zero data leakage programmatically (`src/verify_phase2.py`).

### 2. Exact Configuration
- **Random Seed:** `random_state = 42`
- **Local Environment Versions:**
  - Python: `3.13.2`
  - pandas: `2.3.3` | numpy: `2.4.2` | scikit-learn: `1.8.0` | scipy: `1.17.0` | joblib: `1.5.3`
  - `imbalanced-learn`: not installed locally (will be installed on Google Colab for Phase 3 inside-fold resampling)
- **Split Strategy:**
  - **Pima (`768` rows):** Stratified `80% Train (614) / 20% Locked Test (154)` + **5-Fold Stratified CV** strictly inside the 80% Train split (`data/splits/pima_splits.json`).
  - **BRFSS (`229,781` deduplicated rows):** Stratified `70% Train (160,846) / 15% Validation (34,467) / 15% Locked Test (34,468)` (`data/splits/brfss_splits.npz` + `data/splits/brfss_splits_manifest.json`).
- **Preprocessing Pipelines (`src/preprocessing.py`):**
  - **Pima (`build_pima_preprocessor`, outputs 10 features):**
    1. `ZeroToNaNTransformer`: converts exact `0`s in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` to `NaN` (preserves valid `Pregnancies = 0`). Accepts both DataFrames and 2D NumPy arrays for XAI compatibility.
    2. `BinaryMissingIndicator`: appends unscaled `0.0/1.0` flags `SkinThickness_missing` and `Insulin_missing`.
    3. Clinical feature branch supports 3 strategies for fair Phase 3 CV comparison — **all using `RobustScaler`** (keeping all real extreme patients):
       - `median`: `SimpleImputer(strategy="median")` → `RobustScaler()`
       - `knn`: `RobustScaler()` → `KNNImputer(n_neighbors=5, weights="distance")` *(scaled first so `Insulin` does not dominate Euclidean distances)*
       - `iterative`: `IterativeImputer(random_state=42, max_iter=15, min_value=0.0)` → `RobustScaler()`
  - **BRFSS (`build_brfss_preprocessor`, outputs 21 features):**
    - `ordinal_cont` (7 cols: `BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`): `SimpleImputer(strategy="median")` → `RobustScaler()` (retains high BMI values safely).
    - `binary` (14 cols): `SimpleImputer(strategy="most_frequent")` (unscaled `{0.0, 1.0}`).

### 3. Results Summary

#### A. Locked Split Class Distributions
**Pima (80% Train / 20% Test, 5-Fold CV inside Train):**

| Split | Total | Class 0 (No Diabetes) | Class 1 (Diabetes) |
|---|---:|---:|---:|
| Train (CV pool) | 614 (79.95%) | 400 (65.15%) | 214 (34.85%) |
| Test (locked) | 154 (20.05%) | 100 (64.94%) | 54 (35.06%) |

**BRFSS `diabetes_012` (70% / 15% / 15% after removing 23,899 exact duplicates):**

| Split | Total | Class 0 (No Diabetes) | Class 1 (Prediabetes) | Class 2 (Diabetes) |
|---|---:|---:|---:|---:|
| Train | 160,846 (70.00%) | 133,038 (82.71%) | 3,241 (2.02%) | 24,567 (15.27%) |
| Validation | 34,467 (15.00%) | 28,508 (82.71%) | 694 (2.01%) | 5,265 (15.28%) |
| Test (locked) | 34,468 (15.00%) | 28,509 (82.71%) | 694 (2.01%) | 5,265 (15.28%) |

#### B. Zero-Leakage & Pipeline Verification (`src/verify_phase2.py`)
- **Pima:**
  - `0` train/test index overlap; `0` CV-fold vs. test overlap; exact `614` + `154` = `768` coverage.
  - All 3 imputer pipelines (`median`, `knn`, `iterative`) produced shape `(614, 10)` train / `(154, 10)` test with `0` `NaN`s and `0` `Inf`s.
  - Binary flags `SkinThickness_missing` and `Insulin_missing` matched exact `{0, 1}` impossible-zero masks; `Pregnancies = 0` preserved untouched; NumPy-array input matched DataFrame output exactly.
  - Fit-scope proof: `SimpleImputer.statistics_`, `RobustScaler.center_`, and `RobustScaler.scale_` matched **`X_train` exclusively** (not full dataset medians/IQRs).
- **BRFSS:**
  - Confirmed `253,680 - 23,899 = 229,781` rows; `0` index overlap; **`0` exact full-row duplicate overlaps** (row-hash check across all 22 columns) between Train, Validation, and Test.
  - Output shapes `(160846, 21)`, `(34467, 21)`, `(34468, 21)` with `0` `NaN`s and `0` `Inf`s; 14 binary columns strictly `{0.0, 1.0}`.
  - Fit-scope proof: `RobustScaler.center_` and `RobustScaler.scale_` matched **`X_train` exclusively**.
- **Saved Source & Manifest Files:** `src/__init__.py`, `src/config.py`, `src/data_loader.py`, `src/preprocessing.py`, `src/build_splits.py`, `src/verify_phase2.py`, `data/splits/pima_splits.json`, `data/splits/brfss_splits.npz`, `data/splits/brfss_splits_manifest.json`.
- **Figures Saved:** None (split & pipeline phase).

### 4. Edge Cases Handled
- **Long UCI Pima headers:** Automatically mapped to canonical short names inside `src/data_loader.py` (while also accepting already-short headers gracefully).
- **Distance-based KNN imputation bias:** Scaled clinical features with `RobustScaler` *before* `KNNImputer` inside the Pima pipeline so large-scale `Insulin` values do not drown out `DiabetesPedigreeFunction`.
- **Unscaled binary missingness flags:** Kept `SkinThickness_missing` and `Insulin_missing` as crisp `{0.0, 1.0}` flags instead of centering/scaling them, making XAI explanations and Streamlit display cleaner.
- **XAI array compatibility:** `ZeroToNaNTransformer` and `BinaryMissingIndicator` handle both `pandas.DataFrame` and `numpy.ndarray` inputs cleanly for Phase 5 (`SHAP`, `LIME`, `Alibi`).
- **Extreme values & noisy labels:** Retained all real extreme Pima patients and BRFSS high-`BMI` rows using `RobustScaler`; retained all `1,834` BRFSS conflicting-label survey profiles.
- **Zero models trained; locked test sets untouched.**

**Status: `[APPROVED]`** *(Approved by Lead Researcher on 2026-12-28)*

## 2026-12-28 — Phase 3 Setup (6 Supervised Baselines + Standardized Tuning — Colab-Ready)

### 1. What We Did & Why
- Prepared the repository for GitHub collaboration (`README.md`, updated `.gitignore` blocking raw CSVs and heavy binary models while allowing `src/`, `notebooks/`, `results/`, `figures/`, `data/splits/`, and docs, branch renamed to `main`, remote `origin` set to `https://github.com/Yelli05/Diabetes_Prediction_Project.git`).
- Built modular, reusable Phase 3 training, evaluation, and plotting code in `src/`:
  - `src/metrics.py` — computes all mandatory binary and 3-class metrics (`Accuracy`, `Balanced Accuracy`, macro/weighted/per-class `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`, `train_time_sec`, `inference_time_ms`, `inference_ms_per_1k`) plus colorblind-friendly **300-DPI** figures (confusion matrix grids, ROC & PR curves, comparison bar charts).
  - `src/phase3_models.py` — defines all 6 supervised baseline models (`LogisticRegression`, `SVM`, `KNN`, `DecisionTree`, `RandomForest`, `ANN`) with **standardized hyperparameter search spaces** across both datasets and a self-contained sklearn-compatible `KerasMLPClassifier` (avoids fragile `scikeras` version conflicts on Colab; uses Dropout, Adam, EarlyStopping with stratified internal val split, and explicit `compute_class_weight` dict passed to `.fit()`).
  - `src/run_phase3_baselines.py` — orchestrates Pima imputation comparison (`median` vs. `knn` vs. `iterative` inside locked 5-Fold CV), standardized `RandomizedSearchCV(n_iter=12, random_state=42)` on both datasets, 100%-`X_train` refit & `X_val` evaluation for BRFSS, saving of `.joblib`/`.keras` artifacts, unified `results/hyperparameters_phase3.csv`, and `--dry-run` local smoke-test mode.
- Created a self-contained Google Colab notebook (`notebooks/Phase3_Baselines_Colab.ipynb`, 9 cells, nbformat 4) that mounts Google Drive, pulls the repo, verifies Phase 2 zero-leakage checks, runs Pima + BRFSS Phase 3 pipelines, displays 300-DPI plots inline, and backs up all `models/`, `results/`, and `figures/` safely to Drive.

### 2. Exact Configuration (Uniform Methodology Across Both Datasets)
- **Random Seed:** `random_state = 42`
- **Hyperparameter Search:** `RandomizedSearchCV(n_iter=12, scoring="f1_macro", random_state=42)`
  - **Pima (`614` Train rows):** 5-Fold Stratified CV on `X_train` (after locking winning imputer from `median` / `knn` / `iterative` comparison using LR, DT, RF reference models). `154`-row Test set stays **LOCKED**.
  - **BRFSS (`160,846` Train rows):** 3-Fold Stratified CV on a stratified **20% tuning subset** (`~32,169` rows) → refit winning hyperparameters on **100% of `X_train` (`160,846` rows)** → evaluate on `X_val` (`34,467` rows). `34,468`-row Test set stays **LOCKED**.

| Model | Standardized Search Space (`param_dist`) | Pima Imbalance Handling | BRFSS Imbalance Handling |
|---|---|---|---|
| `LogisticRegression` | `C`: `[0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]`; `tol`: `[1e-4, 1e-3]` | `class_weight='balanced'` | `class_weight='balanced'` |
| `SVM` | Pima (RBF `SVC`): `C`: `[0.1..10.0]`, `gamma`: `['scale','auto',0.01,0.05,0.1]` · BRFSS (Calibrated `LinearSVC`): `C`: `[0.01..5.0]`, `tol`: `[1e-4,1e-3,1e-2]` | `class_weight='balanced'` | `class_weight='balanced'` (scalable `LinearSVC` + sigmoid `CalibratedClassifierCV(cv=3)`) |
| `KNN` | `n_neighbors`: `[5, 7, 11, 15, 21, 31]`; `weights`: `['uniform','distance']`; `p`: `[1, 2]` | Distance weighting tested (65/35 ratio mild) | Inside-fold `RandomUnderSampler` (`capped_ratio_sampling_strategy`: caps Class 0 & 2 at `3×` Class 1) |
| `DecisionTree` | `max_depth`: `[3, 5, 7, 10, 15, None]`; `min_samples_split`: `[2, 5, 10, 20]`; `min_samples_leaf`: `[1, 2, 5, 10, 20]`; `criterion`: `['gini','entropy']` | `class_weight='balanced'` | `class_weight='balanced'` |
| `RandomForest` | `n_estimators`: `[100, 200, 300]`; `max_depth`: `[6, 10, 15, 20, None]`; `min_samples_split`: `[2, 5, 10]`; `min_samples_leaf`: `[1, 2, 5, 10]`; `max_features`: `['sqrt','log2']` | `class_weight='balanced'` | `class_weight='balanced'` |
| `ANN` (Keras MLP) | `hidden_units`: `[32, 64, 128]`; `n_layers`: `[1, 2, 3]`; `dropout_rate`: `[0.1, 0.25, 0.4]`; `learning_rate`: `[5e-4, 1e-3, 3e-3]`; `batch_size`: `[16,32,64]` (Pima) / `[256,512,1024]` (BRFSS) | Explicit `compute_class_weight('balanced')` dict passed to `.fit()` | Explicit `compute_class_weight('balanced')` dict passed to `.fit()` |

### 3. Results Summary
- **Local Verification (`--dry-run` smoke test only — NOT final paper metrics):**
  - Command: `python -m src.run_phase3_baselines --dry-run` (90 Pima rows / 360 BRFSS train rows / 120 BRFSS val rows, `n_iter=2`, `cv=2`).
  - Result: **PASSED (exit code 0)** — zero syntax, pipeline, metric, or shape bugs across all 6 models on both datasets.
  - Notebook validation: `notebooks/Phase3_Baselines_Colab.ipynb` validated as valid `nbformat 4` JSON (`9` cells).
- **Full Colab Training Results:** *Pending execution of `notebooks/Phase3_Baselines_Colab.ipynb` on Google Colab.* Once executed, final metrics (`results/*.csv`), tuned hyperparameters (`results/hyperparameters_phase3.csv`), and 300-DPI figures (`figures/*.png`) will be pulled back into this log.

### 4. Edge Cases Handled
- **Scalable BRFSS SVM:** Exact RBF `SVC` would freeze/OOM on 160k rows; used `CalibratedClassifierCV(LinearSVC(class_weight='balanced', dual='auto', max_iter=3000), cv=3, method='sigmoid')`.
- **Dynamic inside-fold KNN resampling:** Implemented top-level picklable `capped_ratio_sampling_strategy` callable for `imblearn`'s `RandomUnderSampler` so majority classes are capped at `3×` Class 1 dynamically on *each* fold (20% tuning subset, full `X_train` refit, and dry-run), preventing 41:1 Prediabetes washout and preserving `joblib` serialization.
- **No `scikeras` dependency conflicts:** Wrote self-contained `KerasMLPClassifier` wrapper supporting `RandomizedSearchCV`, stratified internal EarlyStopping validation split (guaranteeing rare Class 1 stays represented), explicit `class_weight` dict, and clean separate `.keras` + `_preprocessor.joblib` + `_meta.json` saving.
- **Basic laptop safety:** Local dry-run used a temporary `NumpyFallbackMLP` warning when TensorFlow was absent locally; full Keras ANN runs on Google Colab.

**Status: `[APPROVED — EXECUTED ON GOOGLE COLAB]`** *(Approved by Lead Researcher on 2026-12-28)*

## 2026-12-28 — Phase 3 Results (6 Supervised Baselines — Executed on Google Colab)

### 1. What We Did & Why
- Executed `notebooks/Phase3_Baselines_Colab.ipynb` end-to-end on Google Colab (T4 GPU runtime) using the locked Phase 2 splits (`random_state = 42`), keeping both final test sets (`Pima Test = 154`, `BRFSS Test = 34,468`) strictly untouched.
- Compared `median`, `knn`, and `iterative` imputation inside Pima's locked 5-Fold Stratified CV before tuning all 6 supervised baselines.
- Trained and evaluated all 6 tuned baselines on both datasets using standardized `RandomizedSearchCV(n_iter=12, scoring="f1_macro", random_state=42)`.
- Downloaded and placed all CSV/JSON tables (`results/`), 300-DPI figures (`figures/`), and pre-trained artifacts (`models/`, local + Drive only) into the project repository.

### 2. Exact Configuration & Colab Environment
- **Colab Runtime Versions (`results/phase3_env_versions.json`):**
  - Python: `3.13.18` | Platform: `Linux-6.6.159+-x86_64-with-glibc2.39`
  - NumPy: `2.4.6` | pandas: `2.2.3` | scikit-learn: `1.6.1` | SciPy: `1.16.3`
  - imbalanced-learn: `0.14.2` | joblib: `1.6.0` | TensorFlow: `2.22.0` | Keras: `3.15.1` | Matplotlib: `3.10.0`
- **Winning Pima Imputer:** `median` (highest average Macro-F1 across LR, DT, RF reference models; details below).
- **Chosen Final Hyperparameters (`results/hyperparameters_phase3.csv`):**

| Dataset | Model | Winning Hyperparameters | Best CV Macro-F1 | Tune Time (s) |
|---|---|---|---:|---:|
| Pima | `LogisticRegression` | `C=0.5, tol=0.0001` | 0.7430 | 3.83 |
| Pima | `SVM` (RBF `SVC`) | `C=2.0, gamma=0.01` | 0.7244 | 5.69 |
| Pima | `KNN` | `n_neighbors=11, weights='distance', p=1` | 0.7071 | 1.67 |
| Pima | `DecisionTree` | `max_depth=5, min_samples_split=20, min_samples_leaf=1, criterion='entropy'` | 0.7081 | 1.47 |
| Pima | `RandomForest` | `n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=2, max_features='log2'` | 0.7501 | 28.19 |
| Pima | `ANN` (Keras MLP) | `n_layers=1, hidden_units=128, dropout_rate=0.25, learning_rate=0.0005, batch_size=16` | 0.7319 | 776.35 |
| BRFSS | `LogisticRegression` | `C=0.001, tol=0.0001` | 0.4243 | 15.95 |
| BRFSS | `SVM` (Cal. `LinearSVC`) | `C=0.5, tol=0.01` | 0.3868 | 17.31 |
| BRFSS | `KNN` (3× undersamp.) | `n_neighbors=11, weights='uniform', p=1` | 0.4112 | 28.48 |
| BRFSS | `DecisionTree` | `max_depth=3, min_samples_split=10, min_samples_leaf=2, criterion='gini'` | 0.4036 | 5.44 |
| BRFSS | `RandomForest` | `n_estimators=300, max_depth=20, min_samples_split=10, min_samples_leaf=1, max_features='sqrt'` | 0.4451 | 102.17 |
| BRFSS | `ANN` (Keras MLP) | `n_layers=3, hidden_units=128, dropout_rate=0.25, learning_rate=0.003, batch_size=1024` | 0.4170 | 520.43 |

### 3. Results Summary

#### A. Pima Imputation Strategy Comparison (`results/pima_imputation_comparison.csv`)
Averaged across `LogisticRegression`, `DecisionTree`, and `RandomForest` (5-Fold Stratified CV on Train):

| Imputer | Avg Macro-F1 | Avg Balanced Acc | Avg ROC-AUC | Avg PR-AUC |
|---|---:|---:|---:|---:|
| **`median` (selected)** | **0.7278** | **0.7333** | **0.8142** | **0.7107** |
| `knn` | 0.7207 | 0.7303 | 0.8138 | 0.7047 |
| `iterative` | 0.7205 | 0.7293 | 0.8088 | 0.6953 |

#### B. Pima 6 Tuned Baselines — 5-Fold Stratified CV (`results/pima_phase3_cv_metrics.csv`, Test `154` LOCKED)

| Model | Accuracy | Balanced Acc | Macro-Prec | Diabetes Recall (C1) | Macro-F1 (mean ± std) | Weighted-F1 | ROC-AUC | PR-AUC | Train (s) | Inf. ms / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RandomForest` | 0.7704 | **0.7554** | 0.7497 | 0.7059 | **0.7501 ± 0.0600** | **0.7714** | 0.8333 | 0.7416 | 0.4666 | 560.63 |
| `LogisticRegression` | 0.7606 | 0.7523 | 0.7427 | 0.7246 | 0.7430 ± **0.0349** | 0.7629 | **0.8431** | **0.7442** | 0.0939 | 124.40 |
| `SVM` (RBF) | **0.7736** | 0.7307 | **0.7612** | 0.5888 | 0.7390 ± 0.0645 | 0.7676 | 0.8311 | 0.7243 | 0.0557 | 79.68 |
| `ANN` (Keras MLP) | 0.7460 | 0.7477 | 0.7323 | **0.7529** | 0.7319 ± 0.0318 | 0.7499 | 0.8292 | 0.7268 | 12.9535 | 3545.04 |
| `DecisionTree` | 0.7248 | 0.7229 | 0.7100 | 0.7157 | 0.7081 ± 0.0343 | 0.7284 | 0.7860 | 0.6508 | 0.0153 | 64.58 |
| `KNN` | 0.7493 | 0.6991 | 0.7283 | 0.5332 | 0.7071 ± 0.0837 | 0.7406 | 0.7876 | 0.6616 | 0.0130 | 169.06 |

*(Note: Pooled OOF ROC-AUC shown on `pima_phase3_roc_pr_curves.png` differs slightly from mean-of-5-folds ROC-AUC in CSV, e.g., LR `0.839` pooled vs. `0.8431` mean. Both are exact under their respective definitions and will be clearly distinguished in paper captions.)*

#### C. BRFSS `diabetes_012` 6 Tuned Baselines — Validation Set `n=34,467` (`results/brfss_phase3_val_metrics.csv`, Test `34,468` LOCKED)

| Model | Acc | Bal Acc | Rec C0 | **Rec C1 (Prediab)** | Rec C2 (Diab) | Macro-F1 | Wtd-F1 | Macro ROC-AUC | PR-AUC C1 | PR-AUC Macro | Train (s) | Inf. ms / 1k | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RandomForest` | 0.7712 | 0.4756 | 0.8228 | 0.0115 | 0.5924 | **0.4463** | 0.7830 | 0.7448 | 0.0291 | **0.4637** | 41.97 | 45.19 | **521.7 MB** |
| `ANN` (Keras) | 0.6337 | 0.4944 | 0.6367 | 0.1671 | **0.6794** | 0.4193 | 0.6986 | 0.7539 | 0.0331 | 0.4619 | 13.57 | 73.01 | 0.19 MB |
| `LogisticRegression` | 0.6249 | **0.4969** | 0.6423 | **0.2709** | 0.5774 | 0.4185 | 0.6993 | 0.7478 | 0.0310 | 0.4581 | 8.22 | 0.73 | 0.005 MB |
| `KNN` (3× US) | 0.6836 | 0.4697 | 0.7026 | 0.0418 | 0.6648 | 0.4149 | 0.7209 | 0.7010 | 0.0255 | 0.4230 | 0.23 | **565.36** | 3.99 MB |
| `DecisionTree` | 0.5801 | 0.4744 | 0.5829 | 0.2291 | 0.6112 | 0.3928 | 0.6583 | 0.6958 | 0.0244 | 0.4188 | 0.38 | 0.53 | 0.006 MB |
| `SVM` (Cal. Lin.) | **0.8317** | 0.3808 | **0.9746** | **0.0000** | 0.1679 | 0.3871 | **0.7886** | **0.7577** | **0.0348** | 0.4608 | 3.85 | 2.04 | 0.007 MB |

- **Saved 300-DPI Figures (`figures/`):**
  - `figures/pima_phase3_comparison.png`
  - `figures/pima_phase3_roc_pr_curves.png`
  - `figures/pima_phase3_oof_confusion_matrices.png`
  - `figures/brfss_phase3_comparison.png`
  - `figures/brfss_phase3_roc_pr_curves.png`
  - `figures/brfss_phase3_confusion_matrices.png`

### 4. Key Research Observations & Edge Cases Noted
- **Pima:** `RandomForest` (`Macro-F1 = 0.7501`), `LogisticRegression` (`ROC-AUC = 0.8431`, `PR-AUC = 0.7442`, lowest F1 variance `±0.0349`), and `ANN` (`Diabetes Recall = 0.7529`, catching `161/214` positive cases) are the top 3 diverse candidates for Phase 4 ensembles/hybrids.
- **BRFSS Probability Calibration Trap (Crucial Paper Finding):** `SVM` achieved the **highest** Macro-OVR ROC-AUC (`0.7577`) and **highest** Prediabetes PR-AUC (`0.0348`) yet **`0.00%` Prediabetes Recall** (`0/694` predicted!) because sigmoid `CalibratedClassifierCV` mapped balanced `LinearSVC` margins back to imbalanced training priors (82.7% / 2.0% / 15.3%).
- **BRFSS Prediabetes Signal Is Faint:** Class-1 PR-AUC ranges `0.0244–0.0348` vs. `0.0201` prevalence baseline — motivating Phase 4's gradient boosting (`XGBoost`/`LightGBM`/`HistGradientBoosting`), stacking/voting hybrids, and **validation-tuned probability thresholds/class multipliers**.
- **Deployment Footprint (for Phase 6 Streamlit App):** `brfss_baseline_RandomForest.joblib` is `521.7 MB` on disk (`max_depth=20, n_estimators=300`) and `KNN` takes `19.5s` for `34,467` rows (`565 ms / 1k`), whereas `LogisticRegression`, `SVM`, and `ANN` (`0.19 MB`) are sub-megabyte and fast.
- **Local/Colab Version Note:** Colab ran scikit-learn `1.6.1` + NumPy `2.4.6`; local laptop has scikit-learn `1.8.0` + NumPy `2.4.2`. For Phase 6 Streamlit loading, verify `.joblib` / `.keras` compatibility locally (or pin versions in `requirements.txt`).
- **Tuning-Bias Disclosure:** Pima 5-Fold CV metrics reflect the winning hyperparameter configuration selected across those same 5 folds; unbiased final paper metrics will come exclusively from the locked 154-row Test set (and BRFSS locked 34,468-row Test set) once Phase 4 selects the final models.
- **Note on Pima ANN runtime:** `776s` (~13 min) on Colab T4 GPU due to CUDA launch overhead + `tf.function` retracing on tiny 491-row folds; zero impact on metric correctness.

**Status: `[APPROVED]`** *(Approved by Lead Researcher on 2026-12-28; paused here for project guide review before Phase 4)*

## 2026-12-30 — Phase 4 Setup (Ensembles, Custom ANN+GBDT Hybrid, Threshold Tuning & Locked Test Eval — Colab-Ready)

### 1. What We Did & Why
- Built modular Phase 4 scripts designed to push minority-class sensitivity and Macro-F1 beyond Phase 3 baselines, resolve BRFSS's `SVM` sigmoid-calibration trap, keep final deployment bundles `< 25 MB`, and run **one single unbiased final evaluation** on both locked Test sets (`Pima = 154`, `BRFSS = 34,468`):
  - `src/phase4_models.py` — defines lightweight boosting models (`XGBoost`, `LightGBM`, `HistGradientBoostingClassifier`), `FastKerasEmbedder` (with CPU routing for `<5,000`-row Pima fits & direct batched forward pass to avoid `tf.function` retracing), and uniform raw-input `.predict_proba(X)` wrappers (`SoftVotingEnsemble`, `StackingEnsemble`, `ANNGBDTHybrid`, `ThresholdedClassifierWrapper`) with native `.keras` + `.joblib` bundle saving/reloading.
  - `src/phase4_stats_and_thresholds.py` — implements binary OOF threshold optimization (Pima), 3-class probability-multiplier coarse-to-fine grid search (BRFSS `X_val`, unconstrained Macro-F1 + screening-aware `Recall_C1 >= 0.15`), **McNemar's test** (exact binomial when `b+c<25`, continuity-corrected chi-squared otherwise), **Paired Bootstrap (`n=2,000`)** for 95% CIs on `Δ Macro-F1` and `Δ Balanced Acc`, **5-Fold Paired t-test**, and 300-DPI diagnostic plots.
  - `src/run_phase4_ensembles.py` — full leak-free orchestrator ensuring all OOF predictions, meta-learners, ANN embeddings, soft-voting weights, and thresholds are fit **exclusively** on Train/CV (Pima) or Train/Val (BRFSS) before the locked Test sets are evaluated once.
- Built self-contained Google Colab notebook `notebooks/Phase4_Ensembles_Hybrids_Colab.ipynb` (9 cells, valid `nbformat 4`) with Google Drive mounting, Phase 3 baseline loading, automatic `xgboost`/`lightgbm`/`imbalanced-learn` installation, inline 300-DPI previews, and Drive backup.

### 2. Exact Architecture & Methodology
- **Random Seed:** `random_state = 42` | **Deployment Gate:** `< 25 MB` per model bundle (avoiding embedding Phase 3's `521.7 MB` BRFSS `RandomForest`).
- **6 Phase 4 Models (both datasets):**
  1. `XGBoost` (`tree_method='hist'`, balanced `sample_weight`, `RandomizedSearchCV(n_iter=12)`)
  2. `LightGBM` (`class_weight='balanced'`, `RandomizedSearchCV(n_iter=12)`)
  3. `HistGradientBoosting` (`class_weight='balanced'`, selected over CatBoost for Python 3.13 Colab wheel reliability and `<2 MB` footprint, `RandomizedSearchCV(n_iter=12)`)
  4. `SoftVoting` (OOF Macro-F1–proportional weighted average of Top Booster + `LogisticRegression` + `ANN`)
  5. `Stacking` (regularized `LogisticRegression(C=0.5, class_weight='balanced')` meta-learner trained strictly on out-of-fold probabilities from all 5 diverse families)
  6. `ANN_GBDT_Hybrid` (**Custom Feature-Level Fusion Contribution:** Stage-1 K-fold OOF Keras MLP penultimate hidden embedding `h(x)` [`16-dim` Pima / `32-dim` BRFSS] + calibrated probabilities `p_ann(x)` concatenated with preprocessed tabular features → Stage-2 balanced `LightGBM` head)
- **Threshold / Calibration Optimization:**
  - **Pima:** Binary threshold `t* ∈ [0.15, 0.85]` tuned strictly on 5-fold OOF probabilities (primary: `Macro-F1`; secondary: clinical screening `Precision >= 0.50` & `Specificity >= 0.60`).
  - **BRFSS:** 3-class multipliers `m = (1.0, m_1, m_2)` tuned strictly on `X_val` (`34,467` rows) for **both** Phase 3 baselines (`SVM`, `LogisticRegression`, `RandomForest`) and all 6 Phase 4 models (primary: `Macro-F1`; secondary: screening-aware `Recall_C1 >= 0.15`).
- **Final Unbiased Test & Statistical Significance:**
  - Locked `Pima Test (154)` and `BRFSS Test (34,468)` evaluated once at the end using frozen thresholds/multipliers.
  - Reports McNemar's test, Paired Bootstrap (`n=2,000`, `random_state=42`), and Pima 5-Fold Paired t-test (`results/phase4_statistical_tests.csv`).

### 3. Local Verification Summary
- **`python -m src.run_phase4_ensembles --dry-run`:** **PASSED** (`exit code 0`, tiny subsets, `n_iter=2`, `n_boot=40` — verified zero bugs across boosting, OOF stacking, SoftVoting, `ANN_GBDT_Hybrid` feature fusion, bundle serialization, threshold/multiplier optimization, McNemar/bootstrap/t-test, and `<25 MB` gate).
- **Notebook JSON & 300-DPI plot tests:** **PASSED** (`9` cells, valid `nbformat 4`, both new diagnostic plot functions rendered cleanly).
- **Full Colab Execution:** *Pending user run of `notebooks/Phase4_Ensembles_Hybrids_Colab.ipynb`.*

### 4. Edge Cases Handled
- **CPU oversubscription prevention on Colab:** Set `n_jobs=1` on outer `RandomizedSearchCV` for BRFSS boosters so XGBoost/LightGBM use their own internal multithreading cleanly without 2× thread contention or RAM spikes.
- **Fast Pima ANN:** Routed `<5,000`-row fits to `/CPU:0` and used batched direct forward pass `model(x, training=False)` — eliminating the 13-minute T4 GPU launch/retracing bottleneck observed in Phase 3.
- **Missing booster / baseline graceful fallback:** If a Phase 3 baseline `.joblib` cannot be loaded across library versions, rebuilds deterministically from the logged Phase 3 hyperparameters.
- **Zero Keras pickling failures:** Ensemble/hybrid `.save_bundle()` stores Keras weights in native `.keras` format and sklearn components in `.joblib`, reassembling cleanly via `.load_bundle()`.

**Status: `[PENDING USER APPROVAL — READY FOR GOOGLE COLAB EXECUTION]`**
