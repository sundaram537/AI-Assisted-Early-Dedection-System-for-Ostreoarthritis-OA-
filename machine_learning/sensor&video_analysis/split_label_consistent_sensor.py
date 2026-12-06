
import os
import pandas as pd

from sklearn.model_selection import train_test_split

INPUT_FILE = (
    "datasets/processed/label_consistent_sensor/"
    "sensor_features_label_consistent.csv"
)

OUTPUT_DIR = (
    "datasets/processed/label_consistent_sensor/"
    "participant_split"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# One row per participant for stratified splitting.
participants = (
    df.groupby("Name", as_index=False)
    .agg(health_label=("health_label", "first"))
)

# Verify one label per participant.
label_counts = df.groupby("Name")["health_label"].nunique()

if (label_counts > 1).any():
    raise ValueError("Conflicting participant labels detected.")

# Split participants, not individual sensor windows.
train_names, test_names = train_test_split(
    participants["Name"],
    test_size=0.20,
    random_state=42,
    stratify=participants["health_label"]
)

train = df[df["Name"].isin(train_names)].copy()
test = df[df["Name"].isin(test_names)].copy()

# Verify no participant leakage.
overlap = set(train["Name"]) & set(test["Name"])

if overlap:
    raise ValueError("Participant leakage detected!")

# Save datasets.
train.to_csv(
    os.path.join(OUTPUT_DIR, "sensor_train.csv"),
    index=False
)

test.to_csv(
    os.path.join(OUTPUT_DIR, "sensor_test.csv"),
    index=False
)

# Save participant assignments for reproducibility.
assignments = pd.DataFrame({
    "Name": list(train_names) + list(test_names),
    "split": (
        ["train"] * len(train_names)
        + ["test"] * len(test_names)
    )
})

assignments.to_csv(
    os.path.join(OUTPUT_DIR, "participant_split_assignments.csv"),
    index=False
)

print("\n========== PARTICIPANT-LEVEL SENSOR SPLIT ==========")

print("Training participants:", train["Name"].nunique())
print("Testing participants:", test["Name"].nunique())

print("Training rows:", len(train))
print("Testing rows:", len(test))

print("\nTraining participant labels:")
print(
    train.groupby("Name")["health_label"]
    .first()
    .value_counts()
)

print("\nTesting participant labels:")
print(
    test.groupby("Name")["health_label"]
    .first()
    .value_counts()
)

print("\nParticipant overlap:", len(overlap))

print("\nTraining activity counts:")
print(train["activity"].value_counts())

print("\nTesting activity counts:")
print(test["activity"].value_counts())

print("\nSaved files in:", OUTPUT_DIR)
print("PARTICIPANT SPLIT COMPLETED")
