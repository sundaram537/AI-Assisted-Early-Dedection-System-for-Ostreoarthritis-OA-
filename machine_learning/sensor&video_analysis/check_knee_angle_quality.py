
import pandas as pd
import numpy as np

path = "results/gait_feature_pilot/participant_001_frame_angles.csv"

df = pd.read_csv(path)

print("\n========== KNEE ANGLE QUALITY REPORT ==========")

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence]

    print("\n====================================")
    print("SEQUENCE:", sequence)
    print("====================================")

    for side in ["left", "right"]:

        col = side + "_knee_angle"

        values = data[col].dropna()

        if len(values) < 2:
            print(side, ": Insufficient measurements")
            continue

        differences = values.diff().dropna().abs()

        print("\n", side.upper(), "KNEE")

        print("Valid frames:", len(values))
        print("Missing frames:", data[col].isna().sum())

        print("Mean angle:", round(values.mean(), 2))
        print("Median angle:", round(values.median(), 2))

        print(
            "Median frame-to-frame change:",
            round(differences.median(), 2)
        )

        print(
            "95th percentile angle change:",
            round(differences.quantile(0.95), 2)
        )

        print(
            "Changes above 20 degrees:",
            int((differences > 20).sum())
        )

        print(
            "Changes above 40 degrees:",
            int((differences > 40).sum())
        )

print("\nQuality analysis completed.")
