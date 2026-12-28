"""
Project-wide constants and schema definitions (single source of truth).
"""

from __future__ import annotations

from pathlib import Path

# Reproducibility
RANDOM_STATE: int = 42

# Directory paths
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
SPLITS_DIR: Path = DATA_DIR / "splits"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = ROOT_DIR / "figures"
APP_DIR: Path = ROOT_DIR / "app"

# Raw dataset paths (never modified)
PIMA_RAW_PATH: Path = DATA_DIR / "Pima Indians Diabetes Database.csv"
BRFSS_RAW_PATH: Path = DATA_DIR / "diabetes_012_health_indicators_BRFSS2015.csv"

# Split artifact paths
PIMA_SPLITS_PATH: Path = SPLITS_DIR / "pima_splits.json"
BRFSS_SPLITS_NPZ_PATH: Path = SPLITS_DIR / "brfss_splits.npz"
BRFSS_SPLITS_MANIFEST_PATH: Path = SPLITS_DIR / "brfss_splits_manifest.json"

# ---------------------------------------------------------------------------
# Pima Indians Diabetes Database (Binary Clinical Lab Dataset)
# ---------------------------------------------------------------------------
PIMA_COLUMN_MAP: dict[str, str] = {
    "Number of times pregnant": "Pregnancies",
    "Plasma glucose concentration a 2 hours in an oral glucose tolerance test": "Glucose",
    "Diastolic blood pressure (mm Hg)": "BloodPressure",
    "Triceps skin fold thickness (mm)": "SkinThickness",
    "2-Hour serum insulin (mu U/ml)": "Insulin",
    "Body mass index (weight in kg/(height in m)^2)": "BMI",
    "Diabetes pedigree function": "DiabetesPedigreeFunction",
    "Age (years)": "Age",
    "Class variable (0 or 1)": "Outcome",
}

PIMA_TARGET_COL: str = "Outcome"
PIMA_FEATURE_COLS: list[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
PIMA_IMPOSSIBLE_ZERO_COLS: list[str] = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]
# Approved Phase 2 decision: binary missingness-indicator flags for high-missingness features
PIMA_MISSING_FLAG_COLS: list[str] = [
    "SkinThickness",
    "Insulin",
]
PIMA_CLASS_NAMES: dict[int, str] = {
    0: "No Diabetes",
    1: "Diabetes",
}
PIMA_TEST_SIZE: float = 0.20
PIMA_N_CV_FOLDS: int = 5

# ---------------------------------------------------------------------------
# CDC BRFSS 2015 Health Indicators (3-Class Survey Dataset)
# ---------------------------------------------------------------------------
BRFSS_TARGET_COL: str = "Diabetes_012"
BRFSS_BINARY_COLS: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]
BRFSS_ORDINAL_CONT_COLS: list[str] = [
    "BMI",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "Age",
    "Education",
    "Income",
]
BRFSS_FEATURE_COLS: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]
BRFSS_CLASS_NAMES: dict[int, str] = {
    0: "No Diabetes",
    1: "Prediabetes",
    2: "Diabetes",
}
# Stratified 70% Train / 15% Validation / 15% Test
BRFSS_TRAIN_SIZE: float = 0.70
BRFSS_VAL_SIZE: float = 0.15
BRFSS_TEST_SIZE: float = 0.15
