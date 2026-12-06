
import os
import pandas as pd

FEATURE_FILE = "datasets/processed/sensor_features.csv"
QUALITY_FILE = "results/sensor_source_quality/participant_quality_report.csv"

OUTPUT_DIR = "datasets/processed/label_consistent_sensor"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "sensor_features_label_consistent.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

features = pd.read_csv(FEATURE_FILE)
quality = pd.read_csv(QUALITY_FILE)

# Retain participants with consistent labels only.
valid_names = quality.loc[
    ~quality["label_mismatch"],
    "Name"
].tolist()

clean = features[
    features["Name"].isin(valid_names)
].copy()

# Validate both activities are present.
coverage = clean.groupby("Name")["activity"].nunique()

if not (coverage == 2).all():
    raise ValueError(
        "Some retained participants do not have both activities."
    )

# Validate one label per participant across activities.
label_counts = clean.groupby("Name")["health_label"].nunique()

if (label_counts > 1).any():
    raise ValueError(
        "Conflicting labels remain in the new dataset."
    )

# Report dataset details.
print("\n========== LABEL-CONSISTENT SENSOR DATASET ==========")
print("Original rows:", len(features))
print("Retained participants:", clean["Name"].nunique())
print("Excluded participants:", features["Name"].nunique() - clean["Name"].nunique())
print("Retained rows:", len(clean))

print("\nActivity counts:")
print(clean["activity"].value_counts())

print("\nLabel counts:")
print(clean["health_label"].value_counts())

print("\nLabels by activity:")
print(pd.crosstab(clean["activity"], clean["health_label"]))

print("\nParticipant/activity coverage:")
print(clean.groupby("Name")["activity"].nunique().value_counts())

# Save without changing the original files.
clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
print("DATASET CREATED SUCCESSFULLY")
