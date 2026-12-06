
import pandas as pd
import numpy as np

path = (
    "results/gait_feature_pilot/"
    "participant_001_valid_gait_features.csv"
)

df = pd.read_csv(path)

print("\n========== WALKING DIRECTION CONSISTENCY ==========")

if len(df) != 2:
    print("Expected exactly two sequence records.")
    raise SystemExit

features = [
    "left_mean",
    "right_mean",
    "left_std",
    "right_std",
    "left_robust_range",
    "right_robust_range",
    "left_mean_abs_change",
    "right_mean_abs_change",
    "left_right_mean_difference",
    "left_right_std_difference"
]

first = df.iloc[0]
second = df.iloc[1]

for feature in features:

    value1 = first[feature]
    value2 = second[feature]

    difference = abs(value1 - value2)

    print("\nFeature:", feature)
    print("Left-to-right:", round(value1, 3))
    print("Right-to-left:", round(value2, 3))
    print("Absolute difference:", round(difference, 3))

print("\nConsistency comparison completed.")
