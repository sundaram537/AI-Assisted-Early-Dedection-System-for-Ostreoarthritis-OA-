
import os
import pandas as pd
import numpy as np

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/demographic_label_audit"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["BMI"] = pd.to_numeric(df["BMI"], errors="coerce")

# One row per participant and activity
participant_df = (
    df.groupby(["Name", "activity"], as_index=False)
    .agg(
        Age=("Age", "first"),
        BMI=("BMI", "first"),
        health_label=("health_label", "first"),
        unique_labels=("health_label", "nunique")
    )
)

print("\n========== BASIC DATA AUDIT ==========")
print("Participant-activity groups:", len(participant_df))
print("Unique participants:", participant_df["Name"].nunique())
print("Missing Age:", participant_df["Age"].isna().sum())
print("Missing BMI:", participant_df["BMI"].isna().sum())

print("\n========== AGE AND BMI BY HEALTH LABEL ==========")

summary = (
    participant_df.groupby("health_label")
    .agg(
        groups=("Name", "count"),
        age_mean=("Age", "mean"),
        age_std=("Age", "std"),
        age_min=("Age", "min"),
        age_max=("Age", "max"),
        bmi_mean=("BMI", "mean"),
        bmi_std=("BMI", "std"),
        bmi_min=("BMI", "min"),
        bmi_max=("BMI", "max")
    )
)

print(summary.round(2).to_string())

summary.to_csv(f"{OUTPUT_DIR}/label_demographic_summary.csv")

print("\n========== LABEL COUNTS BY AGE ==========")

participant_df["age_group"] = pd.cut(
    participant_df["Age"],
    bins=[0, 30, 40, 50, 60, 70, 100],
    right=False
)

age_table = pd.crosstab(
    participant_df["age_group"],
    participant_df["health_label"]
)

print(age_table.to_string())
age_table.to_csv(f"{OUTPUT_DIR}/age_label_crosstab.csv")

print("\n========== LABEL COUNTS BY BMI ==========")

participant_df["bmi_group"] = pd.cut(
    participant_df["BMI"],
    bins=[0, 18.5, 25, 30, 35, 40, 100],
    right=False
)

bmi_table = pd.crosstab(
    participant_df["bmi_group"],
    participant_df["health_label"]
)

print(bmi_table.to_string())
bmi_table.to_csv(f"{OUTPUT_DIR}/bmi_label_crosstab.csv")

print("\n========== EXACT AGE + BMI COMBINATION AUDIT ==========")

combination_counts = (
    participant_df.groupby(["Age", "BMI"])["health_label"]
    .agg(
        records="count",
        unique_labels="nunique",
        labels=lambda x: ",".join(sorted(x.unique()))
    )
    .reset_index()
)

conflicting_combinations = combination_counts[
    combination_counts["unique_labels"] > 1
]

print("Unique Age-BMI combinations:", len(combination_counts))
print(
    "Combinations associated with multiple labels:",
    len(conflicting_combinations)
)

if len(conflicting_combinations):
    print(conflicting_combinations.to_string(index=False))
else:
    print("No exact Age-BMI combination has multiple labels.")

combination_counts.to_csv(
    f"{OUTPUT_DIR}/age_bmi_label_combinations.csv",
    index=False
)

print("\n========== PARTICIPANT LABEL CONSISTENCY ==========")

participant_labels = (
    participant_df.groupby("Name")["health_label"]
    .agg(
        unique_labels="nunique",
        labels=lambda x: ",".join(sorted(x.unique()))
    )
    .reset_index()
)

conflicts = participant_labels[
    participant_labels["unique_labels"] > 1
]

print("Participants with different labels across activities:", len(conflicts))

if len(conflicts):
    print(conflicts.to_string(index=False))

print("\n========== AGE/BMI CORRELATIONS ==========")

for column in ["Age", "BMI"]:
    print(f"\n{column}:")

    for label in sorted(participant_df["health_label"].unique()):
        values = participant_df.loc[
            participant_df["health_label"] == label,
            column
        ]

        print(
            f"{label}: mean={values.mean():.2f}, "
            f"median={values.median():.2f}, "
            f"std={values.std():.2f}"
        )

participant_df.to_csv(
    f"{OUTPUT_DIR}/participant_activity_demographics.csv",
    index=False
)

print("\nResults saved in:", OUTPUT_DIR)
print("DEMOGRAPHIC LABEL AUDIT COMPLETED")
