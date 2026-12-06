
import os
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


INPUT_FILE = (
    r"datasets\processed\sensor_features.csv"
)

TRAIN_FILE = (
    r"datasets\processed\sensor_train.csv"
)

TEST_FILE = (
    r"datasets\processed\sensor_test.csv"
)


print("Loading sensor feature dataset...")

df = pd.read_csv(INPUT_FILE)

X = df.drop(columns=["health_label"])
y = df["health_label"]
groups = df["Name"]

# Five folds: use one fold as the test set.
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

# Verify participant separation.
train_participants = set(train_df["Name"])
test_participants = set(test_df["Name"])

overlap = train_participants.intersection(
    test_participants
)

print("\n========== PARTICIPANT SPLIT REPORT ==========")

print("Total records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTotal participants:", df["Name"].nunique())
print("Training participants:", len(train_participants))
print("Testing participants:", len(test_participants))

print("\nParticipants in both sets:", len(overlap))

if overlap:
    print("ERROR: Participant leakage detected!")
    print(sorted(overlap))
    raise SystemExit

print("\nTraining health-label distribution:")
print(
    train_df["health_label"]
    .value_counts()
    .to_string()
)

print("\nTesting health-label distribution:")
print(
    test_df["health_label"]
    .value_counts()
    .to_string()
)

print("\nTraining activity distribution:")
print(
    train_df["activity"]
    .value_counts()
    .to_string()
)

print("\nTesting activity distribution:")
print(
    test_df["activity"]
    .value_counts()
    .to_string()
)

print("\nConflicting-label participants in training:")
train_conflicts = (
    train_df.groupby("Name")["health_label"]
    .nunique()
    .gt(1)
    .sum()
)

print(train_conflicts)

print("\nConflicting-label participants in testing:")
test_conflicts = (
    test_df.groupby("Name")["health_label"]
    .nunique()
    .gt(1)
    .sum()
)

print(test_conflicts)

# Save the datasets.
os.makedirs("datasets/processed", exist_ok=True)

train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

print("\nTraining dataset saved:")
print(TRAIN_FILE)

print("\nTesting dataset saved:")
print(TEST_FILE)

print("\n========== SPLIT COMPLETED ==========")
