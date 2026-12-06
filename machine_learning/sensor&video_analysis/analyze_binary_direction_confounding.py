
import os
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = "results/video_gait_full_inventory"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "independent_gait_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "direction_confounding_audit"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DIRECTIONS = [
    "Left_to_Right",
    "Right_to_Left"
]

# =========================================================
# FEATURE DEFINITIONS
# =========================================================

FEATURES = {
    "left_knee": [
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
    ],

    "right_knee": [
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
    ],

    "bilateral": [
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
}

PASS_COLUMNS = {
    "left_knee": "left_passes_2s",
    "right_knee": "right_passes_2s",
    "bilateral": "bilateral_passes_2s"
}

# =========================================================
# LOAD DATA
# =========================================================

print("=" * 85)
print("BINARY KOA DIRECTION AND RECORDING-CONFOUNDING AUDIT")
print("=" * 85)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required = [
    "participant_id",
    "category",
    "severity",
    "sequence",
    "fps",
    "total_frames"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df["severity"] = df["severity"].astype(str).str.strip()

df["sequence"] = df["sequence"].astype(str).str.strip()

df["binary_label"] = np.where(
    df["severity"] == "Healthy",
    "Healthy",
    "KOA"
)

# IDs can repeat across categories and severity groups.
df["group_id"] = (
    df["category"].astype(str) + "_"
    + df["severity"].astype(str) + "_"
    + df["participant_id"].astype(str)
)

df["duration_seconds"] = (
    pd.to_numeric(df["total_frames"], errors="coerce")
    / pd.to_numeric(df["fps"], errors="coerce").replace(0, np.nan)
)

print("\nLoaded video records:", len(df))

print("\nDirection counts:")
print(df["sequence"].value_counts(dropna=False))

print("\nBinary label counts:")
print(df["binary_label"].value_counts())

# =========================================================
# STORAGE
# =========================================================

feature_results = []
quality_results = []
class_count_results = []

# =========================================================
# DATASET AND DIRECTION ANALYSIS
# =========================================================

for dataset_name, feature_cols in FEATURES.items():

    print("\n" + "=" * 85)
    print("DATASET:", dataset_name)
    print("=" * 85)

    pass_col = PASS_COLUMNS[dataset_name]

    if pass_col not in df.columns:
        raise ValueError(f"Missing pass column: {pass_col}")

    for direction in DIRECTIONS:

        subset = df[
            (df["sequence"] == direction)
            & (df[pass_col] == True)
        ].copy()

        subset = subset[
            subset["severity"].isin(
                ["Healthy", "Early", "Moderate", "Severe"]
            )
        ].copy()

        print("\n-----------------------------------------------")
        print("Direction:", direction)
        print("-----------------------------------------------")

        print("Usable video records:", len(subset))
        print(
            "Unique participant groups:",
            subset["group_id"].nunique()
        )

        print("\nClass counts:")
        print(subset["binary_label"].value_counts())

        counts = subset.groupby(
            "binary_label"
        )["group_id"].nunique()

        class_count_results.append({
            "dataset": dataset_name,
            "direction": direction,
            "healthy_groups": int(counts.get("Healthy", 0)),
            "koa_groups": int(counts.get("KOA", 0)),
            "total_groups": int(subset["group_id"].nunique())
        })

        if subset["binary_label"].nunique() != 2:
            print("Skipping: both classes are not represented.")
            continue

        # -------------------------------------------------
        # FEATURE-WISE CLASS SEPARATION
        # -------------------------------------------------

        for feature in feature_cols:

            if feature not in subset.columns:
                continue

            values = pd.to_numeric(
                subset[feature],
                errors="coerce"
            )

            valid = values.notna()

            feature_data = subset.loc[valid].copy()
            feature_values = values.loc[valid]

            if feature_data["binary_label"].nunique() != 2:
                continue

            if feature_values.nunique() < 2:
                continue

            y_true = (
                feature_data["binary_label"] == "KOA"
            ).astype(int)

            raw_auc = roc_auc_score(
                y_true,
                feature_values
            )

            separation_auc = max(
                raw_auc,
                1 - raw_auc
            )

            healthy_values = feature_values[
                feature_data["binary_label"].to_numpy() == "Healthy"
            ]

            koa_values = feature_values[
                feature_data["binary_label"].to_numpy() == "KOA"
            ]

            feature_results.append({

                "dataset": dataset_name,
                "direction": direction,
                "feature": feature,

                "healthy_n": len(healthy_values),
                "koa_n": len(koa_values),

                "healthy_median": healthy_values.median(),
                "koa_median": koa_values.median(),

                "raw_auc": raw_auc,
                "separation_auc": separation_auc

            })

        # -------------------------------------------------
        # RECORDING QUALITY AND FPS
        # -------------------------------------------------

        for label, group in subset.groupby("binary_label"):

            quality_results.append({

                "dataset": dataset_name,
                "direction": direction,
                "label": label,

                "video_count": len(group),
                "participant_groups": group["group_id"].nunique(),

                "fps_mean": group["fps"].mean(),
                "fps_median": group["fps"].median(),

                "duration_mean": group["duration_seconds"].mean(),
                "duration_median": group["duration_seconds"].median(),

                "total_frames_mean": group["total_frames"].mean(),
                "total_frames_median": group["total_frames"].median()

            })

# =========================================================
# SAVE RESULTS
# =========================================================

feature_df = pd.DataFrame(feature_results)

quality_df = pd.DataFrame(quality_results)

counts_df = pd.DataFrame(class_count_results)

feature_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "direction_specific_feature_auc.csv"
    ),
    index=False
)

quality_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "direction_recording_quality.csv"
    ),
    index=False
)

counts_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "direction_class_counts.csv"
    ),
    index=False
)

# =========================================================
# DISPLAY TOP FEATURES
# =========================================================

print("\n" + "=" * 85)
print("TOP FEATURES BY DIRECTION")
print("=" * 85)

if not feature_df.empty:

    for (dataset_name, direction), group in feature_df.groupby(
        ["dataset", "direction"]
    ):

        print("\nDATASET:", dataset_name)
        print("DIRECTION:", direction)

        print(
            group.sort_values(
                "separation_auc",
                ascending=False
            )[
                [
                    "feature",
                    "healthy_n",
                    "koa_n",
                    "healthy_median",
                    "koa_median",
                    "separation_auc"
                ]
            ]
            .head(10)
            .round(4)
            .to_string(index=False)
        )

# =========================================================
# DISPLAY RECORDING QUALITY
# =========================================================

print("\n" + "=" * 85)
print("RECORDING QUALITY BY CLASS AND DIRECTION")
print("=" * 85)

if not quality_df.empty:

    print(
        quality_df.round(3).to_string(index=False)
    )

# =========================================================
# FINAL OUTPUT
# =========================================================

print("\n" + "=" * 85)
print("DIRECTION CONFOUNDING AUDIT COMPLETED")
print("=" * 85)

print("\nSaved files:")
print(OUTPUT_DIR)

print("\n1. direction_specific_feature_auc.csv")
print("2. direction_recording_quality.csv")
print("3. direction_class_counts.csv")
