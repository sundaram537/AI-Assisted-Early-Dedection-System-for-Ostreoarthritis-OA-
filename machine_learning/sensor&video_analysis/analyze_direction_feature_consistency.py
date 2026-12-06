
import os
import numpy as np
import pandas as pd

BASE = "results/video_gait_full_inventory"

FILE = os.path.join(
    BASE,
    "independent_gait_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "direction_feature_consistency"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(FILE)

df["group_id"] = (
    df["category"].astype(str)
    + "_"
    + df["severity"].astype(str)
    + "_"
    + df["participant_id"].astype(str)
)

features = {
    "left_knee": [
        "left_independent_mean",
        "left_independent_median",
        "left_independent_std",
        "left_independent_robust_range",
        "left_independent_mean_abs_change",
        "left_independent_change_std"
    ],

    "right_knee": [
        "right_independent_mean",
        "right_independent_median",
        "right_independent_std",
        "right_independent_robust_range",
        "right_independent_mean_abs_change",
        "right_independent_change_std"
    ]
}

all_results = []

print("=" * 75)
print("DIRECTION FEATURE CONSISTENCY ANALYSIS")
print("=" * 75)

for dataset, columns in features.items():

    print("\n" + "=" * 70)
    print("DATASET:", dataset)
    print("=" * 70)

    for column in columns:

        pivot = df.pivot_table(
            index=["group_id", "severity"],
            columns="sequence",
            values=column,
            aggfunc="first"
        )

        if (
            "Left_to_Right" not in pivot.columns
            or "Right_to_Left" not in pivot.columns
        ):
            continue

        paired = pivot.dropna(
            subset=[
                "Left_to_Right",
                "Right_to_Left"
            ]
        ).copy()

        paired["difference"] = (
            paired["Left_to_Right"]
            - paired["Right_to_Left"]
        )

        paired["absolute_difference"] = (
            paired["difference"].abs()
        )

        for (group_id, severity), row in paired.iterrows():

            all_results.append({
                "dataset": dataset,
                "group_id": group_id,
                "severity": severity,
                "feature": column,
                "left_to_right": row["Left_to_Right"],
                "right_to_left": row["Right_to_Left"],
                "difference": row["difference"],
                "absolute_difference": row["absolute_difference"]
            })

        print("\nFeature:", column)
        print("Paired participants:", len(paired))

        print(
            "Mean absolute direction difference:",
            round(
                paired["absolute_difference"].mean(),
                3
            )
        )

        print(
            "Median absolute direction difference:",
            round(
                paired["absolute_difference"].median(),
                3
            )
        )

        print(
            "Maximum absolute direction difference:",
            round(
                paired["absolute_difference"].max(),
                3
            )
        )

results = pd.DataFrame(all_results)

results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "direction_feature_differences.csv"
    ),
    index=False
)

# Compare direction differences across severity labels.
if not results.empty:

    comparison = (
        results.groupby(
            ["dataset", "severity", "feature"]
        )["absolute_difference"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "direction_difference_by_severity.csv"
        ),
        index=False
    )

    print("\n" + "=" * 75)
    print("DIRECTION DIFFERENCES BY SEVERITY")
    print("=" * 75)

    print(comparison.round(3).to_string(index=False))

print("\nSaved output files in:")
print(OUTPUT_DIR)
