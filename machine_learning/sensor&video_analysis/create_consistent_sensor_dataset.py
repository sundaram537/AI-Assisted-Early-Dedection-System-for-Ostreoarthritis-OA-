
import os
import pandas as pd

FEATURE_FILE = "datasets/processed/sensor_features.csv"
QUALITY_FILE = "results/sensor_source_quality/participant_quality_report.csv"

OUTPUT_DIR = "datasets/processed/consistent_sensor"
os.makedirs(OUTPUT_DIR, exist_ok=True)

features = pd.read_csv(FEATURE_FILE)
quality = pd.read_csv(QUALITY_FILE)

# Participants with consistent Age, BMI and labels
valid_names = quality.loc[
    ~quality[
        ["age_mismatch", "bmi_mismatch", "label_mismatch"]
    ].any(axis=1),
    "Name"
].tolist()

clean = features[
    features["Name"].isin(valid_names)
].copy()

# Verify participant and activity coverage
print("\n========== CONSISTENT SENSOR DATASET ==========")

print("Original feature records:", len(features))
print("Selected participants:", len(valid_names))
print("Retained records:", len(clean))
print("Unique participants:", clean["Name"].nunique())

print("\nActivity counts:")
print(clean["activity"].value_counts())

print("\nHealth label counts:")
print(clean["health_label"].value_counts())

print("\nParticipant/activity coverage:")
coverage = clean.groupby("Name")["activity"].nunique()

print(coverage.value_counts().sort_index())

# Check label consistency after filtering
label_counts = (
    clean.groupby("Name")["health_label"]
    .nunique()
)

print(
    "\nParticipants with conflicting labels:",
    int((label_counts > 1).sum())
)

if clean["Name"].nunique() != len(valid_names):
    raise ValueError("Unexpected participant count!")

if (label_counts > 1).any():
    raise ValueError("Conflicting labels remain!")

if not (coverage == 2).all():
    raise ValueError("Some participants do not have both activities!")

output = f"{OUTPUT_DIR}/sensor_features_consistent.csv"

clean.to_csv(output, index=False)

print("\nSaved:", output)
print("CONSISTENT DATASET CREATED")
