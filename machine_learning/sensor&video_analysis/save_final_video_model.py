
import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ==========================================
# CONFIGURATION
# ==========================================

DATA_FILE = (
    "results/video_gait_full_inventory/"
    "prepared_datasets/bilateral_dataset.csv"
)

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "final_video_gait_bilateral_svm.pkl"
)

FEATURE_PATH = os.path.join(
    MODEL_DIR,
    "final_video_gait_feature_columns.pkl"
)

LABEL_PATH = os.path.join(
    MODEL_DIR,
    "final_video_gait_classes.pkl"
)

RANDOM_STATE = 42

# ==========================================
# EXACT 22 BILATERAL FEATURES
# ==========================================

FEATURE_COLUMNS = [
    "left_bilateral_mean",
    "left_bilateral_median",
    "left_bilateral_std",
    "left_bilateral_min",
    "left_bilateral_max",
    "left_bilateral_p05",
    "left_bilateral_p95",
    "left_bilateral_robust_range",
    "left_bilateral_mean_abs_change",
    "left_bilateral_change_std",

    "right_bilateral_mean",
    "right_bilateral_median",
    "right_bilateral_std",
    "right_bilateral_min",
    "right_bilateral_max",
    "right_bilateral_p05",
    "right_bilateral_p95",
    "right_bilateral_robust_range",
    "right_bilateral_mean_abs_change",
    "right_bilateral_change_std",

    "left_right_mean_difference",
    "left_right_std_difference"
]

CLASSES = [
    "Early",
    "Healthy",
    "Moderate",
    "Severe"
]

# ==========================================
# LOAD DATASET
# ==========================================

print("\n" + "=" * 65)
print("SAVING FINAL VISION MODEL 2 - BILATERAL SVM")
print("=" * 65)

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)

# ==========================================
# VERIFY REQUIRED COLUMNS
# ==========================================

required_columns = FEATURE_COLUMNS + ["severity"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ==========================================
# PREPARE FEATURES AND LABELS
# ==========================================

X = df[FEATURE_COLUMNS].apply(
    pd.to_numeric,
    errors="coerce"
)

y = df["severity"].astype(str)

# Remove rows with missing labels or invalid labels.
valid_labels = y.isin(CLASSES)

X = X.loc[valid_labels].copy()
y = y.loc[valid_labels].copy()

# Check that all four classes are represented.
present_classes = set(y.unique())

if present_classes != set(CLASSES):
    raise ValueError(
        f"Unexpected class distribution: {present_classes}"
    )

# Do not allow entirely missing feature columns.
all_missing = X.columns[X.isna().all()].tolist()

if all_missing:
    raise ValueError(
        f"Entirely missing features: {all_missing}"
    )

print("\nFeature count:", len(FEATURE_COLUMNS))
print("Training records:", len(X))
print("Unique participant groups:",
      df.loc[X.index, "group_id"].nunique())

print("\nClass distribution:")
print(y.value_counts().to_string())

# ==========================================
# CREATE FINAL SVM PIPELINE
# ==========================================

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE
        )
    )
])

# ==========================================
# TRAIN ON COMPLETE BILATERAL DATASET
# ==========================================

print("\nTraining final SVM model...")

model.fit(X, y)

print("Training completed.")

# ==========================================
# SAVE MODEL AND METADATA
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, MODEL_PATH)

joblib.dump(
    FEATURE_COLUMNS,
    FEATURE_PATH
)

joblib.dump(
    CLASSES,
    LABEL_PATH
)

print("\nSaved model:", MODEL_PATH)
print("Saved features:", FEATURE_PATH)
print("Saved classes:", LABEL_PATH)

# ==========================================
# VERIFY SAVED MODEL
# ==========================================

loaded_model = joblib.load(MODEL_PATH)

if list(loaded_model.feature_names_in_) != FEATURE_COLUMNS:
    raise RuntimeError(
        "Saved model feature order verification failed."
    )

print("\nSaved model verification: PASSED")
print("Expected input features:", len(FEATURE_COLUMNS))
print("Model classes:", loaded_model.classes_)

print("\n" + "=" * 65)
print("FINAL VISION MODEL 2 SAVED SUCCESSFULLY")
print("=" * 65)

print(
    "\nNote: This model is trained on the complete dataset. "
    "Its training fit is not an independent test result."
)
