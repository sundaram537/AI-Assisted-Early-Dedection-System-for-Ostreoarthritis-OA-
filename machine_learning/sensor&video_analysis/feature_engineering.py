
import os
import pandas as pd

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_PATH = "outputs/pose_quality_report.csv"
OUTPUT_DIR = "results/feature_engineering"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n========== FEATURE ENGINEERING ==========")

# =====================================================
# 2. LOAD DATASET
# =====================================================

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)

# =====================================================
# 3. CHECK REQUIRED COLUMNS
# =====================================================

required_columns = [
    "participant_id",
    "severity",
    "detection_rate",
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

print("\nCreating new features...")

# Average visibility of left and right joints
df["hip_mean_visibility"] = (
    df["left_hip_visibility"] +
    df["right_hip_visibility"]
) / 2

df["knee_mean_visibility"] = (
    df["left_knee_visibility"] +
    df["right_knee_visibility"]
) / 2

df["ankle_mean_visibility"] = (
    df["left_ankle_visibility"] +
    df["right_ankle_visibility"]
) / 2

# Left-right visibility differences
df["hip_visibility_difference"] = abs(
    df["left_hip_visibility"] -
    df["right_hip_visibility"]
)

df["knee_visibility_difference"] = abs(
    df["left_knee_visibility"] -
    df["right_knee_visibility"]
)

df["ankle_visibility_difference"] = abs(
    df["left_ankle_visibility"] -
    df["right_ankle_visibility"]
)

# Average visibility of all six joints
visibility_columns = [
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility"
]

df["overall_mean_visibility"] = df[
    visibility_columns
].mean(axis=1)

# Average visibility of knee and ankle joints
df["lower_limb_mean_visibility"] = df[
    [
        "left_knee_visibility",
        "right_knee_visibility",
        "left_ankle_visibility",
        "right_ankle_visibility"
    ]
].mean(axis=1)

print("New features created successfully.")

# =====================================================
# 5. SELECT INPUT FEATURES
# =====================================================

feature_columns = [
    "detection_rate",

    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",

    "hip_mean_visibility",
    "knee_mean_visibility",
    "ankle_mean_visibility",

    "hip_visibility_difference",
    "knee_visibility_difference",
    "ankle_visibility_difference",

    "overall_mean_visibility",
    "lower_limb_mean_visibility"
]

X = df[feature_columns].copy()

# =====================================================
# 6. PREPARE TARGET LABELS
# =====================================================

severity_mapping = {
    "Healthy": 0,
    "Early": 1,
    "Moderate": 2,
    "Severe": 3
}

df["severity_label"] = df["severity"].map(
    severity_mapping
)

if df["severity_label"].isna().any():
    raise ValueError(
        "Unknown or missing severity labels found."
    )

y = df["severity_label"].astype(int)

# =====================================================
# 7. CHECK FEATURE DATA
# =====================================================

print("\n========== FEATURE INFORMATION ==========")

print("\nSelected features:")
for feature in feature_columns:
    print("-", feature)

print("\nNumber of input features:", len(feature_columns))

print("\nFeature dataset shape:", X.shape)

print("\nTarget distribution:")
print(df["severity"].value_counts())

print("\nMissing values in features:")
print(X.isnull().sum())

if X.isnull().any().any():
    raise ValueError(
        "Missing feature values detected."
    )

# =====================================================
# 8. CREATE FINAL MODEL DATASET
# =====================================================

model_df = X.copy()

# Keep participant ID for group-based splitting later.
model_df.insert(
    0,
    "participant_id",
    df["participant_id"]
)

model_df["severity"] = df["severity"].astype(str)

model_df["severity_label"] = y

# Save prepared dataset
output_file = (
    f"{OUTPUT_DIR}/model_dataset.csv"
)

model_df.to_csv(
    output_file,
    index=False
)

# Save feature names
pd.Series(
    feature_columns,
    name="feature"
).to_csv(
    f"{OUTPUT_DIR}/feature_list.csv",
    index=False
)

# Save label mapping
pd.DataFrame(
    list(severity_mapping.items()),
    columns=["severity", "label"]
).to_csv(
    f"{OUTPUT_DIR}/severity_mapping.csv",
    index=False
)

# =====================================================
# 9. DISPLAY FINAL RESULTS
# =====================================================

print("\n========== FINAL DATASET ==========")

print("Final dataset shape:", model_df.shape)

print("\nFirst five records:")
print(model_df.head())

print("\nSeverity label mapping:")
for severity, label in severity_mapping.items():
    print(f"{severity}: {label}")

print("\nSaved files:")
print("1. model_dataset.csv")
print("2. feature_list.csv")
print("3. severity_mapping.csv")

print("\n======================================")
print("FEATURE ENGINEERING COMPLETED")
print("======================================")
