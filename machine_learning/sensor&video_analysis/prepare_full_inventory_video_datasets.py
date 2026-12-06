
import os
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = (
    "results/video_gait_full_inventory/"
    "independent_gait_features.csv"
)

OUTPUT_DIR = (
    "results/video_gait_full_inventory/"
    "prepared_datasets"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

# Group identifier:
# Numeric IDs can repeat across categories/severities.
# Therefore, do not group by participant_id alone.

df["group_id"] = (
    df["category"].astype(str) + "_"
    + df["severity"].astype(str) + "_"
    + df["participant_id"].astype(str)
)

# ==========================================
# DEFINE FEATURES
# ==========================================

left_features = [
    "left_independent_mean",
    "left_independent_median",
    "left_independent_std",
    "left_independent_min",
    "left_independent_max",
    "left_independent_p05",
    "left_independent_p95",
    "left_independent_robust_range",
    "left_independent_mean_abs_change",
    "left_independent_change_std"
]

right_features = [
    "right_independent_mean",
    "right_independent_median",
    "right_independent_std",
    "right_independent_min",
    "right_independent_max",
    "right_independent_p05",
    "right_independent_p95",
    "right_independent_robust_range",
    "right_independent_mean_abs_change",
    "right_independent_change_std"
]

bilateral_features = [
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

# ==========================================
# DATASET PREPARATION FUNCTION
# ==========================================

def prepare_dataset(
    data,
    feature_columns,
    quality_column,
    output_name
):

    selected = data[
        data[quality_column].fillna(False).astype(bool)
    ].copy()

    # Convert feature columns to numeric
    selected[feature_columns] = selected[
        feature_columns
    ].apply(pd.to_numeric, errors="coerce")

    # Keep only complete feature records
    selected = selected.dropna(
        subset=feature_columns
    ).copy()

    # Preserve metadata separately
    metadata_columns = [
        "participant_id",
        "category",
        "severity",
        "sequence",
        "video_path",
        "group_id"
    ]

    output = selected[
        metadata_columns + feature_columns
    ].copy()

    output_file = os.path.join(
        OUTPUT_DIR,
        output_name
    )

    output.to_csv(output_file, index=False)

    print("\n" + "=" * 55)
    print("DATASET:", output_name)
    print("=" * 55)

    print("Video records:", len(output))
    print("Unique participant groups:",
          output["group_id"].nunique())
    print("Feature count:", len(feature_columns))

    print("\nClass distribution:")
    print(output["severity"].value_counts().to_string())

    print("\nParticipant groups per class:")
    print(
        output.groupby("severity")["group_id"]
        .nunique()
        .to_string()
    )

    print("\nDirection distribution:")
    print(output["sequence"].value_counts().to_string())

    print("\nPaired direction analysis:")

    direction_counts = (
        output.groupby("group_id")["sequence"]
        .nunique()
    )

    print("Groups with both directions:",
          int((direction_counts == 2).sum()))

    print("Groups with one direction:",
          int((direction_counts == 1).sum()))

    print("\nSaved:", output_file)

    return output


# ==========================================
# CREATE THREE DATASETS
# ==========================================

print("\nFULL-INVENTORY GAIT DATASET PREPARATION")
print("Input records:", len(df))

left_data = prepare_dataset(
    df,
    left_features,
    "left_passes_2s",
    "left_knee_dataset.csv"
)

right_data = prepare_dataset(
    df,
    right_features,
    "right_passes_2s",
    "right_knee_dataset.csv"
)

bilateral_data = prepare_dataset(
    df,
    bilateral_features,
    "bilateral_passes_2s",
    "bilateral_dataset.csv"
)

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETED")
print("=" * 55)

print("Left knee:", len(left_data))
print("Right knee:", len(right_data))
print("Bilateral:", len(bilateral_data))
print("Output directory:", OUTPUT_DIR)
