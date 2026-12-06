
import os
import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu

BASE = "results/video_gait_full_inventory"

FEATURE_FILE = os.path.join(
    BASE,
    "participant_level_evaluation",
    "paired_participant_features.csv"
)

PREDICTION_FILE = os.path.join(
    BASE,
    "participant_level_evaluation",
    "participant_oof_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "participant_level_evaluation",
    "early_feature_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(FEATURE_FILE)
pred = pd.read_csv(PREDICTION_FILE)

# Merge participant predictions with extracted features.
data = df.merge(
    pred[["group_id", "dataset", "actual", "predicted"]],
    on=["group_id", "dataset"],
    how="inner",
    validate="one_to_one"
)

print("=" * 75)
print("EARLY-STAGE GAIT FEATURE INVESTIGATION")
print("=" * 75)

print("\nFeature records:", len(df))
print("Matched prediction records:", len(data))

# Dataset-specific features.
FEATURES = {
    "left_knee": [
        c for c in df.columns
        if c.startswith("left_independent_")
    ],

    "right_knee": [
        c for c in df.columns
        if c.startswith("right_independent_")
    ],

    "bilateral": [
        c for c in df.columns
        if c.startswith("left_bilateral_")
        or c.startswith("right_bilateral_")
        or c in [
            "left_right_mean_difference",
            "left_right_std_difference"
        ]
    ]
}

all_summaries = []
all_tests = []

for dataset, feature_columns in FEATURES.items():

    part = data[data["dataset"] == dataset].copy()

    print("\n" + "=" * 75)
    print("DATASET:", dataset)
    print("=" * 75)

    print("Participants:", len(part))
    print("Features:", len(feature_columns))

    # Define participant groups.
    early_correct = part[
        (part["actual"] == "Early")
        & (part["predicted"] == "Early")
    ]

    early_healthy = part[
        (part["actual"] == "Early")
        & (part["predicted"] == "Healthy")
    ]

    early_moderate = part[
        (part["actual"] == "Early")
        & (part["predicted"] == "Moderate")
    ]

    actual_moderate = part[
        part["actual"] == "Moderate"
    ]

    groups = {
        "Early_correct": early_correct,
        "Early_predicted_Healthy": early_healthy,
        "Early_predicted_Moderate": early_moderate,
        "Actual_Moderate": actual_moderate
    }

    print("\nGroup sizes:")
    for name, group in groups.items():
        print(name, ":", len(group))

    # Descriptive feature statistics.
    summary_rows = []

    for feature in feature_columns:

        for group_name, group in groups.items():

            values = pd.to_numeric(
                group[feature],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                continue

            row = {
                "dataset": dataset,
                "group": group_name,
                "feature": feature,
                "count": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75)
            }

            summary_rows.append(row)
            all_summaries.append(row)

    summary_df = pd.DataFrame(summary_rows)

    print("\nFEATURE SUMMARY:")
    if not summary_df.empty:
        print(
            summary_df.round(3).to_string(index=False)
        )

    # Exploratory statistical comparisons.
    comparisons = [
        (
            "Early_correct",
            "Early_predicted_Healthy"
        ),
        (
            "Early_correct",
            "Early_predicted_Moderate"
        ),
        (
            "Early_correct",
            "Actual_Moderate"
        ),
        (
            "Early_predicted_Moderate",
            "Actual_Moderate"
        )
    ]

    for group_a_name, group_b_name in comparisons:

        group_a = groups[group_a_name]
        group_b = groups[group_b_name]

        for feature in feature_columns:

            a = pd.to_numeric(
                group_a[feature],
                errors="coerce"
            ).dropna()

            b = pd.to_numeric(
                group_b[feature],
                errors="coerce"
            ).dropna()

            if len(a) < 2 or len(b) < 2:
                continue

            try:
                statistic, p_value = mannwhitneyu(
                    a,
                    b,
                    alternative="two-sided"
                )

            except ValueError:
                continue

            test_row = {
                "dataset": dataset,
                "feature": feature,
                "comparison": (
                    group_a_name + "_vs_" + group_b_name
                ),
                "n_a": len(a),
                "n_b": len(b),
                "median_a": a.median(),
                "median_b": b.median(),
                "median_difference": (
                    a.median() - b.median()
                ),
                "mann_whitney_p": p_value
            }

            all_tests.append(test_row)

# Save all results.
summary_output = pd.DataFrame(all_summaries)
tests_output = pd.DataFrame(all_tests)

summary_output.to_csv(
    os.path.join(OUTPUT_DIR, "feature_group_summary.csv"),
    index=False
)

tests_output.to_csv(
    os.path.join(OUTPUT_DIR, "feature_statistical_tests.csv"),
    index=False
)

print("\n" + "=" * 75)
print("FEATURE INVESTIGATION COMPLETED")
print("=" * 75)

print("\nSaved files:")
print("feature_group_summary.csv")
print("feature_statistical_tests.csv")

print("\nOutput directory:")
print(OUTPUT_DIR)

if not tests_output.empty:

    print("\nSMALLEST EXPLORATORY P-VALUES:")
    print(
        tests_output.sort_values(
            "mann_whitney_p"
        ).head(20).round(5).to_string(index=False)
    )
