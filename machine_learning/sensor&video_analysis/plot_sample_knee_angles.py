
import pandas as pd
import matplotlib.pyplot as plt
import os

INPUT = (
    "results/gait_feature_pilot/"
    "participant_001_frame_angles.csv"
)

OUTPUT_DIR = "results/gait_feature_pilot/plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT)

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence].copy()

    data = data.sort_values("time_seconds")

    plt.figure(figsize=(14, 6))

    for side in ["left", "right"]:

        column = side + "_knee_angle"

        # Original frame-by-frame measurements
        plt.plot(
            data["time_seconds"],
            data[column],
            alpha=0.35,
            label=side.capitalize() + " knee - raw"
        )

        # Five-frame rolling median for visualization only
        smoothed = data[column].rolling(
            window=5,
            center=True,
            min_periods=1
        ).median()

        plt.plot(
            data["time_seconds"],
            smoothed,
            linewidth=2,
            label=side.capitalize() + " knee - rolling median"
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Estimated 2D knee angle (degrees)")

    plt.title(
        "Participant 001 - " + sequence
    )

    plt.ylim(0, 190)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    filename = sequence + "_angle_plot.png"

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=150
    )

    plt.close()

    print("Saved:", filename)

print("\nAngle visualization completed.")
