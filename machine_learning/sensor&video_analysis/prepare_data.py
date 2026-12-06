
import os
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_PATH = (
    "results/feature_engineering/model_dataset.csv"
)

OUTPUT_DIR = "results/data_preparation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n========== DATA PREPARATION ==========")

# =====================================================
# 2. LOAD DATASET
# =====================================================

df = pd.read_csv(INPUT_PATH)

print("\nDataset shape:", df.shape)

# =====================================================
# 3. DEFINE FEATURES AND TARGET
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

y = df["severity_label"].astype(int)

# =====================================================
# 4. CREATE UNIQUE PARTICIPANT GROUP
# =====================================================

print("\n========== PARTICIPANT GROUPING ==========")

# Participant IDs are reused across severity folders.
# Therefore, combine severity and participant ID.

df["participant_group"] = (
    df["severity"].astype(str)
    + "_"
    + df["participant_id"].astype(str).str.zfill(3)
)

groups = df["participant_group"]

print("Total video records:", len(df))
print("Unique participant groups:", groups.nunique())

print("\nParticipant groups by severity:")

print(
    df.groupby("severity", observed=False)[
        "participant_group"
    ].nunique()
)

# =====================================================
# 5. CHECK GROUP LABEL CONSISTENCY
# =====================================================

labels_per_group = (
    df.groupby("participant_group")["severity_label"]
    .nunique()
)

if (labels_per_group > 1).any():
    raise ValueError(
        "A participant group has multiple severity labels."
    )

print("\nParticipant group consistency: PASSED")

# =====================================================
# 6. CHECK CLASS DISTRIBUTION
# =====================================================

print("\n========== ORIGINAL CLASS DISTRIBUTION ==========")

print(df["severity"].value_counts())

# =====================================================
# 7. PARTICIPANT-INDEPENDENT SPLITTING
# =====================================================

print("\n========== SPLITTING DATA ==========")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

# =====================================================
# 8. VERIFY NO PARTICIPANT LEAKAGE
# =====================================================

train_groups = set(
    train_df["participant_group"]
)

test_groups = set(
    test_df["participant_group"]
)

overlap = train_groups.intersection(test_groups)

if overlap:
    raise ValueError(
        f"Participant leakage detected: {overlap}"
    )

print("\nTraining participant groups:", len(train_groups))
print("Testing participant groups:", len(test_groups))

print("Participant leakage check: PASSED")

# =====================================================
# 9. DISPLAY DISTRIBUTION
# =====================================================

print("\n========== TRAINING DATA ==========")

print("Training records:", len(X_train))

print(
    train_df["severity"].value_counts()
    .sort_index()
)

print("\n========== TESTING DATA ==========")

print("Testing records:", len(X_test))

print(
    test_df["severity"].value_counts()
    .sort_index()
)

# =====================================================
# 10. SAVE DATASETS
# =====================================================

train_df.to_csv(
    f"{OUTPUT_DIR}/train_dataset.csv",
    index=False
)

test_df.to_csv(
    f"{OUTPUT_DIR}/test_dataset.csv",
    index=False
)

pd.Series(
    feature_columns,
    name="feature"
).to_csv(
    f"{OUTPUT_DIR}/feature_list.csv",
    index=False
)

# Save group assignments
pd.DataFrame({
    "training_groups": pd.Series(
        sorted(train_groups)
    ),
    "testing_groups": pd.Series(
        sorted(test_groups)
    )
}).to_csv(
    f"{OUTPUT_DIR}/participant_split.csv",
    index=False
)

# =====================================================
# 11. COMPLETION
# =====================================================

print("\n======================================")
print("DATA PREPARATION COMPLETED")
print("======================================")

print("\nSaved files:")
print("1. train_dataset.csv")
print("2. test_dataset.csv")
print("3. feature_list.csv")
print("4. participant_split.csv")

print("\nOutput folder:", OUTPUT_DIR)
