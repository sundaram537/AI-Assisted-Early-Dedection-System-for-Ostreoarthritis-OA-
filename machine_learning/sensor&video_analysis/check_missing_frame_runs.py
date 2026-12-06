
import pandas as pd
import numpy as np

path = "results/gait_feature_pilot/participant_001_frame_angles.csv"

df = pd.read_csv(path)

print("\n========== MISSING FRAME RUN ANALYSIS ==========")

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence].copy()

    print("\n====================================")
    print("SEQUENCE:", sequence)
    print("====================================")

    for side in ["left", "right"]:

        col = side + "_knee_angle"

        missing = data[col].isna().to_numpy()

        runs = []
        current_run = 0

        for value in missing:

            if value:
                current_run += 1
            else:
                if current_run > 0:
                    runs.append(current_run)
                current_run = 0

        if current_run > 0:
            runs.append(current_run)

        print("\n", side.upper(), "KNEE")

        print("Total missing frames:", int(missing.sum()))

        print("Missing runs:", len(runs))

        print(
            "Longest missing run:",
            max(runs) if runs else 0,
            "frames"
        )

        print(
            "Runs longer than 10 frames:",
            sum(run > 10 for run in runs)
        )

        print(
            "Runs longer than 25 frames:",
            sum(run > 25 for run in runs)
        )

print("\nMissing-frame analysis completed.")
