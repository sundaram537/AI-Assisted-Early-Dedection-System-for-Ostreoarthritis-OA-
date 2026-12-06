
import os
import numpy as np
import pandas as pd

INPUT_FILE = (
    "results/video_gait_10_index_pilot_independent/"
    "independent_gait_features.csv"
)

OUTPUT_DIR = (
    "results/video_gait_10_index_pilot_independent/"
    "prepared_datasets"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# ------------------------------------------
# METADATA AND TARGET
# ------------------------------------------

df["target"] = df["severity"].astype(str)

df["group_id"] = (
    df["category"].astype(str)
    + "_"
    + df["severity"].astype(str)
    + "_"
    + df["participant_id"].astype(str)
)

metadata_columns = [
    "participant_id",
    "category",
    "severity",
    "target",
    "group_id",
    "sequence",
    "video_path",
    "fps",
    "total_frames"
]

# ------------------------------------------
# FEATURE GROUPS
# ------------------------------------------

feature_groups = {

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
        if c.startswith((
            "left_bilateral_",
            "right_bilateral_"
        ))
    ] + [
        "left_right_mean_difference",
        "left_right_std_difference"
    ]
}

pass_columns = {
    "left_knee": "left_passes_2s",
    "right_knee": "right_passes_2s",
    "bilateral": "bilateral_passes_2s"
}

# ------------------------------------------
# CREATE CLEAN DATASETS
# ------------------------------------------

for group_name, feature_columns in feature_groups.items():

    print("\n================================")
    print("DATASET:", group_name)
    print("================================")

    if not feature_columns:
        print("No feature columns found. Skipping.")
        continue

    required_columns = (
        metadata_columns
        + feature_columns
    )

    data = df[required_columns].copy()

    # Require a valid continuous interval
    pass_column = pass_columns[group_name]

    valid_interval = (
        df[pass_column]
        .fillna(False)
        .astype(bool)
    )

    # Require all selected features to be finite
    numeric_features = data[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    finite_features = pd.Series(
        np.isfinite(numeric_features.to_numpy()).all(axis=1),
        index=data.index
    )

    data = data.loc[
        valid_interval & finite_features
    ].copy()

    # Convert features to numeric
    data[feature_columns] = numeric_features.loc[
        data.index
    ]

    # Save
    output_file = os.path.join(
        OUTPUT_DIR,
        group_name + "_dataset.csv"
    )

    data.to_csv(
        output_file,
        index=False
    )

    print("Feature columns:", len(feature_columns))
    print("Usable videos:", len(data))
    print("Unique recording groups:", data["group_id"].nunique())

    print("\nClass counts:")
    print(data["target"].value_counts().sort_index())

    print("\nGroups per class:")
    print(
        data.groupby("target")["group_id"]
        .nunique()
        .sort_index()
    )

    print("\nSaved:", output_file)

print("\nAll three datasets prepared.")
