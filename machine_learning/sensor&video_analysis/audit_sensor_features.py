
import numpy as np
import pandas as pd

FILE = r"datasets\processed\sensor_features.csv"

df = pd.read_csv(FILE)

metadata = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length",
]

feature_columns = [
    col for col in df.columns
    if col not in metadata
]

X = df[feature_columns]

print("========== SENSOR FEATURE AUDIT ==========")

print("\n1. DATASET INFORMATION")

print("Rows:", len(df))
print("Participants:", df["Name"].nunique())
print("Feature columns:", len(feature_columns))

print("\n2. MISSING VALUES")

missing = X.isna().sum().sum()
print("Total missing feature values:", missing)

print("\n3. INFINITE VALUES")

infinite = np.isinf(X.to_numpy()).sum()
print("Total infinite values:", infinite)

print("\n4. ZERO-VARIANCE FEATURES")

zero_variance = [
    col for col in feature_columns
    if X[col].nunique(dropna=False) <= 1
]

print("Count:", len(zero_variance))

if zero_variance:
    print(zero_variance)

print("\n5. FEATURE VALUE DISTRIBUTION")

summary = X.describe(
    percentiles=[0.01, 0.50, 0.95, 0.99]
).T

summary["absolute_max"] = X.abs().max()

print(
    summary[
        ["mean", "std", "min", "1%", "50%",
         "95%", "99%", "max", "absolute_max"]
    ].to_string()
)

print("\n6. PARTICIPANT ACTIVITY COVERAGE")

activity_counts = (
    df.groupby("Name")["activity"]
    .nunique()
)

print("Participants with both activities:",
      (activity_counts == 2).sum())

print("Participants with one activity:",
      (activity_counts == 1).sum())

print("\n7. HEALTH LABEL CONSISTENCY")

labels_per_person = (
    df.groupby("Name")["health_label"]
    .nunique()
)

conflicting = labels_per_person[
    labels_per_person > 1
]

print("Participants with conflicting health labels:",
      len(conflicting))

if len(conflicting) > 0:
    print("\nConflicting participants:")

    details = (
        df[df["Name"].isin(conflicting.index)]
        [["Name", "activity", "health_label"]]
        .drop_duplicates()
        .sort_values("Name")
    )

    print(details.to_string(index=False))

print("\n8. RECORD COUNTS PER PARTICIPANT AND ACTIVITY")

counts = (
    df.groupby(["Name", "activity"])
    .size()
)

print("Minimum sequences per participant/activity:",
      counts.min())

print("Maximum sequences per participant/activity:",
      counts.max())

print("\n9. HEALTH LABEL COUNTS")

print(df["health_label"].value_counts().to_string())

print("\n10. ACTIVITY AND HEALTH LABEL CROSS-TABULATION")

print(
    pd.crosstab(
        df["activity"],
        df["health_label"]
    ).to_string()
)

print("\n========== AUDIT COMPLETED ==========")
