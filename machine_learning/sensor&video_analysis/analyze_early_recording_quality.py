
import os
import numpy as np
import pandas as pd

BASE = "results/video_gait_full_inventory"

PREDICTION_FILE = os.path.join(
    BASE,
    "participant_level_evaluation",
    "participant_oof_predictions.csv"
)

QUALITY_FILE = os.path.join(
    BASE,
    "independent_quality_report.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "participant_level_evaluation",
    "early_recording_quality"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

pred = pd.read_csv(PREDICTION_FILE)
quality = pd.read_csv(QUALITY_FILE)

# Construct the same participant group identifier.
quality["group_id"] = (
    quality["category"].astype(str)
    + "_"
    + quality["severity"].astype(str)
    + "_"
    + quality["participant_id"].astype(str)
)

# Numeric quality fields.
numeric_columns = [
    "fps",
    "total_frames",
    "left_valid_frames",
    "right_valid_frames",
    "both_valid_frames",
    "left_longest_seconds",
    "right_longest_seconds",
    "bilateral_longest_seconds",
    "left_interval_count",
    "right_interval_count",
    "bilateral_interval_count"
]

for col in numeric_columns:
    quality[col] = pd.to_numeric(
        quality[col],
        errors="coerce"
    )

# Calculate valid-frame percentages.
quality["left_valid_pct"] = (
    quality["left_valid_frames"]
    / quality["total_frames"] * 100
)

quality["right_valid_pct"] = (
    quality["right_valid_frames"]
    / quality["total_frames"] * 100
)

quality["bilateral_valid_pct"] = (
    quality["both_valid_frames"]
    / quality["total_frames"] * 100
)

# Define the appropriate knee-specific quality fields.
settings = {
    "left_knee": {
        "valid_pct": "left_valid_pct",
        "longest": "left_longest_seconds",
        "intervals": "left_interval_count",
        "passes": "left_passes_2s"
    },

    "right_knee": {
        "valid_pct": "right_valid_pct",
        "longest": "right_longest_seconds",
        "intervals": "right_interval_count",
        "passes": "right_passes_2s"
    },

    "bilateral": {
        "valid_pct": "bilateral_valid_pct",
        "longest": "bilateral_longest_seconds",
        "intervals": "bilateral_interval_count",
        "passes": "bilateral_passes_2s"
    }
}

all_video_results = []
all_participant_results = []

print("=" * 75)
print("EARLY PARTICIPANT RECORDING QUALITY ANALYSIS")
print("=" * 75)

for dataset, config in settings.items():

    print("\n" + "=" * 70)
    print("DATASET:", dataset)
    print("=" * 70)

    predictions = pred[
        pred["dataset"] == dataset
    ].copy()

    q = quality.merge(
        predictions[
            ["group_id", "actual", "predicted", "correct"]
        ],
        on="group_id",
        how="inner",
        validate="many_to_one"
    )

    valid_pct = config["valid_pct"]
    longest = config["longest"]
    intervals = config["intervals"]
    passes = config["passes"]

    # Keep the quality record of every video.
    q["duration_seconds"] = (
        q["total_frames"] / q["fps"]
    )

    q["recording_group"] = np.select(
        [
            (q["actual"] == "Early")
            & (q["predicted"] == "Early"),

            (q["actual"] == "Early")
            & (q["predicted"] == "Healthy"),

            (q["actual"] == "Early")
            & (q["predicted"] == "Moderate")
        ],
        [
            "Early_correct",
            "Early_predicted_Healthy",
            "Early_predicted_Moderate"
        ],
        default="Other"
    )

    early = q[q["actual"] == "Early"].copy()

    print("\nEarly video counts by prediction:")
    print(
        early.groupby(
            ["recording_group", "sequence"]
        ).size().to_string()
    )

    # Video-level quality summary.
    metrics = [
        "fps",
        "duration_seconds",
        valid_pct,
        longest,
        intervals
    ]

    video_summary = (
        early.groupby("recording_group")[metrics]
        .agg(["count", "mean", "median"])
    )

    print("\nVIDEO-LEVEL QUALITY SUMMARY:")
    print(video_summary.round(3).to_string())

    # Pass rates by participant prediction group.
    print("\nTWO-SECOND QUALITY PASS RATES:")

    pass_summary = early.groupby(
        "recording_group"
    )[passes].agg(["count", "sum", "mean"])

    print(pass_summary.round(3).to_string())

    # Direction-specific quality.
    print("\nQUALITY BY WALKING DIRECTION:")

    direction_summary = early.groupby(
        ["recording_group", "sequence"]
    )[metrics].mean()

    print(direction_summary.round(3).to_string())

    # Participant-level aggregation:
    # Average across that participant's available recording directions.
    participant_summary = (
        early.groupby(
            [
                "group_id",
                "actual",
                "predicted",
                "correct"
            ],
            as_index=False
        )
        .agg(
            video_count=("sequence", "nunique"),
            fps_mean=("fps", "mean"),
            duration_mean=("duration_seconds", "mean"),
            valid_pct_mean=(valid_pct, "mean"),
            longest_interval_mean=(longest, "mean"),
            longest_interval_min=(longest, "min"),
            interval_count_mean=(intervals, "mean"),
            quality_pass_count=(passes, "sum"),
            quality_pass_rate=(passes, "mean")
        )
    )

    participant_summary["dataset"] = dataset

    print("\nPARTICIPANT-LEVEL QUALITY:")
    print(
        participant_summary.to_string(index=False)
    )

    all_video_results.append(
        early.assign(dataset=dataset)
    )

    all_participant_results.append(
        participant_summary
    )

# Save results.
video_results = pd.concat(
    all_video_results,
    ignore_index=True
)

participant_results = pd.concat(
    all_participant_results,
    ignore_index=True
)

video_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "early_video_quality_details.csv"
    ),
    index=False
)

participant_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "early_participant_quality_summary.csv"
    ),
    index=False
)

print("\n" + "=" * 75)
print("QUALITY ANALYSIS COMPLETED")
print("=" * 75)

print("\nSaved:")
print("early_video_quality_details.csv")
print("early_participant_quality_summary.csv")

print("\nOutput folder:")
print(OUTPUT_DIR)
