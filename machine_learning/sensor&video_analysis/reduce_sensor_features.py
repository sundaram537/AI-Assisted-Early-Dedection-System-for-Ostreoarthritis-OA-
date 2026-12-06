
import os
import pandas as pd
import numpy as np

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/sensor_feature_reduction"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading training data...")

df = pd.read_csv(INPUT_FILE)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

# Aggregate records by participant and activity.
grouped = (
    df.groupby(["Name", "activity"])[features]
    .mean()
    .reset_index()
)

X = grouped[features]

print("Original features:", len(features))
print("Participant/activity records:", len(X))

# Correlation analysis.
corr = X.corr().abs()

upper = corr.where(
    np.triu(np.ones(corr.shape), k=1).astype(bool)
)

threshold = 0.95

to_drop = [
    column
    for column in upper.columns
    if any(upper[column] >= threshold)
]

selected_features = [
    feature
    for feature in features
    if feature not in to_drop
]

print("\n========== FEATURE REDUCTION ==========")
print("Correlation threshold:", threshold)
print("Original features:", len(features))
print("Removed features:", len(to_drop))
print("Remaining features:", len(selected_features))

print("\nRemoved features:")
for feature in to_drop:
    print(feature)

print("\nRemaining features:")
for feature in selected_features:
    print(feature)

# Save the feature list.
pd.DataFrame({
    "selected_feature": selected_features
}).to_csv(
    f"{OUTPUT_DIR}/selected_features.csv",
    index=False
)

# Save participant-level aggregated data.
grouped[
    ["Name", "activity"] + selected_features
].to_csv(
    f"{OUTPUT_DIR}/reduced_participant_features.csv",
    index=False
)

print("\nFiles saved in:", OUTPUT_DIR)
print("FEATURE REDUCTION COMPLETED")
