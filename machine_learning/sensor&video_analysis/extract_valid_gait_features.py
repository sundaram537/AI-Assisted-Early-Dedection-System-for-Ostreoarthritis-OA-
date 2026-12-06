
import pandas as pd
import numpy as np
import os

INPUT_FILE = "results/gait_feature_pilot/participant_001_frame_angles.csv"

OUTPUT_DIR = "results/gait_feature_pilot"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "participant_001_valid_gait_features.csv"
)

FPS = 50

df = pd.read_csv(INPUT_FILE)

results = []

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence].reset_index(drop=True)

    both_valid = (
        data["left_knee_angle"].notna() &
        data["right_knee_angle"].notna()
    ).to_numpy()

    # Identify continuous bilateral valid intervals
    runs = []
    start = None

    for i, valid in enumerate(both_valid):

        if valid and start is None:
            start = i

        elif not valid and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append((start, len(both_valid) - 1))

    if not runs:
        continue

    # Select the longest continuous interval
    start, end = max(
        runs,
        key=lambda x: x[1] - x[0] + 1
    )

    segment = data.iloc[start:end + 1].copy()

    left = segment["left_knee_angle"].to_numpy()
    right = segment["right_knee_angle"].to_numpy()

    def calculate_features(values, prefix):

        changes = np.diff(values)

        return {
            prefix + "_mean": np.mean(values),
            prefix + "_median": np.median(values),
            prefix + "_std": np.std(values),
            prefix + "_min": np.min(values),
            prefix + "_max": np.max(values),
            prefix + "_p05": np.percentile(values, 5),
            prefix + "_p95": np.percentile(values, 95),
            prefix + "_robust_range": (
                np.percentile(values, 95) -
                np.percentile(values, 5)
            ),
            prefix + "_mean_abs_change": (
                np.mean(np.abs(changes))
                if len(changes) else np.nan
            ),
            prefix + "_change_std": (
                np.std(changes)
                if len(changes) else np.nan
            )
        }

    row = {
        "sequence": sequence,
        "start_frame": start,
        "end_frame": end,
        "valid_frames": len(segment),
        "duration_seconds": len(segment) / FPS
    }

    row.update(calculate_features(left, "left"))
    row.update(calculate_features(right, "right"))

    row["left_right_mean_difference"] = abs(
        np.mean(left) - np.mean(right)
    )

    row["left_right_std_difference"] = abs(
        np.std(left) - np.std(right)
    )

    results.append(row)

output = pd.DataFrame(results)

output.to_csv(OUTPUT_FILE, index=False)

print("\n========== VALID GAIT FEATURE EXTRACTION ==========")

print(output.to_string(index=False))

print("\nSaved:", OUTPUT_FILE)
print("\nFeature extraction completed.")
