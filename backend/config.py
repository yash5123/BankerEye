import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
DATASET_DIR = BASE_DIR / "dataset"
SAVED_MODELS_DIR = BACKEND_DIR / "saved_models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure runtime directories exist
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_RAW_PATH = DATASET_DIR / "Data Cleaning & Splitting" / "1_uci_bank_marketing_canonical" / "01_Raw_Data" / "bank-full.csv"
DATA_CLEAN_PATH = DATASET_DIR / "Data Cleaning & Splitting" / "1_uci_bank_marketing_canonical" / "03_Clean_Data" / "bank-full_clean.csv"

# Default primary dataset candidate files (canonical benchmark datasets only)
DATASET_CANDIDATES = [
    DATA_CLEAN_PATH,
    DATA_RAW_PATH,
]


# Explicit dataset path override from env if set
ENV_DATASET_PATH = os.getenv("DATASET_PATH")
if ENV_DATASET_PATH:
    custom_path = Path(ENV_DATASET_PATH)
    if not custom_path.is_absolute():
        custom_path = BASE_DIR / custom_path
    DATASET_CANDIDATES.insert(0, custom_path)

# Expected model pipeline filenames for health and cache integrity
EXPECTED_MODEL_FILES = [
    "logistic_regression_pipeline.joblib",
    "decision_tree_pipeline.joblib",
    "knn_pipeline.joblib",
    "random_forest_pipeline.joblib",
]

# Flask configuration (FLASK_DEBUG defaults to False for security)
# Cloud deployment platforms (Render, Railway, Heroku) inject PORT and require binding to 0.0.0.0
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0" if (os.getenv("RENDER") or os.getenv("PORT")) else "127.0.0.1")
FLASK_PORT = int(os.getenv("PORT", os.getenv("FLASK_PORT", 5000)))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")

# Training & Splitting configuration
DEFAULT_TEST_SIZE = 0.20
VAL_SPLIT_RATIO = 0.20
RANDOM_STATE = 42
SEED = RANDOM_STATE  # Unified random seed across all experiments

# Reproducibility & Statistical Audit Parameters
BOOTSTRAP_B = 5000  # Number of paired bootstrap resamples for CIs
TOST_DELTA_F1 = 0.02  # Two One-Sided Tests (TOST) equivalence margin for F1
TOST_DELTA_AUC = 0.01  # TOST equivalence margin for ROC-AUC

# Cost Matrix Parameters (assumed costs for financial sensitivity analysis)
COST_FP = 3.0  # Assumed cost of an unnecessary telemarketing call ($3.00)
COST_FP_RANGE = (2.0, 5.0)  # Sensitivity bounds for C_FP
COST_FN = 250.0  # Assumed opportunity cost of a missed term deposit subscription ($250.00)
COST_FN_RANGE = (200.0, 500.0)  # Sensitivity bounds for C_FN

# Result directories
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# FEATURE SCHEMA & ANTI-LEAKAGE BREAKDOWN:
# - Total columns in dataset: 17 (16 features + 1 target 'y')
# - Target variable: 'y' (binary: 'yes' / 'no', deposit subscribed)
# - Excluded feature: 'duration' (call duration in seconds; excluded for anti-leakage)
# - Input features used for ML prediction: 15 (6 numerical + 9 categorical)
# ==============================================================================

# Target column name
TARGET_COLUMN = "y"

# Explicitly excluded columns for main prediction experiment (anti-leakage requirement)
EXCLUDED_FEATURES_MAIN = ["duration"]

# Expected input features for model training and validation (15 features total: 6 numerical + 9 categorical)
NUMERICAL_FEATURES = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing", "loan", 
    "contact", "month", "poutcome"
]
ALL_INPUT_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
