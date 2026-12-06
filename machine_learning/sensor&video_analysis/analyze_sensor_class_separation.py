
import os
import warnings
import pandas as pd

from sklearn.feature_selection import f_classif

warnings.filterwarnings("ignore")

INPUT_FILE = r"datasets\processed\sensor_train.csv"
OUTPUT_DIR = "results/sensor_feature_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading training dataset...")

df = pd.read_csv(INPUT_FILE)

excluded = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

features = [
    col for col in df.columns
    if col not in excluded
]

# Aggregate augmented sequences by participant and activity.
grouped = (
    df.groupby(["Name", "activity"])
    .agg({
        **{col: "mean" for col in features},
        "health_label": "nunique"
    })
    .reset_index()
)

if (grouped["health_label"] != 1).any():
    raise ValueError(
        "Conflicting labels within participant/activity groups."
    )

# Recover the unique health label for each group.
labels = (
    df.groupby(["Name", "activity"])["health_label"]
    .first()
    .reset_index(drop=True)
)

grouped["health_label"] = labels

X = grouped[features]
y = grouped["health_label"]

print("\n========== DATA SUMMARY ==========")
print("Original training sequences:", len(df))
print("Participant/activity groups:", len(grouped))
print("Unique participants:", grouped["Name"].nunique())
print("Features:", len(features))

print("\nHealth label distribution:")
print(y.value_counts())

print("\nActivity and health label distribution:")
print(pd.crosstab(
    grouped["activity"],
    grouped["health_label"]
))

# Overall feature separation.
scores, p_values = f_classif(X, y)

importance = pd.DataFrame({
    "feature": features,
    "f_score": scores,
    "p_value": p_values
})

importance = importance.sort_values(
    "f_score",
    ascending=False
)

importance.to_csv(
    f"{OUTPUT_DIR}/overall_feature_separation.csv",
    index=False
)

print("\n========== TOP 15 FEATURES ==========")
print(
    importance.head(15).to_string(index=False)
)

# Save class-wise feature averages.
class_means = grouped.groupby("health_label")[features].mean()

class_means.to_csv(
    f"{OUTPUT_DIR}/class_feature_means.csv"
)

# Analyze Walking and Climbing separately.
for activity in sorted(grouped["activity"].unique()):

    subset = grouped[grouped["activity"] == activity]

    print("\n========================================")
    print("ACTIVITY:", activity)
    print("========================================")

    print("\nClass distribution:")
    print(subset["health_label"].value_counts())

    if subset["health_label"].nunique() < 2:
        print("Not enough classes for feature comparison.")
        continue

    activity_scores, activity_p = f_classif(
        subset[features],
        subset["health_label"]
    )

    activity_importance = pd.DataFrame({
        "feature": features,
        "f_score": activity_scores,
        "p_value": activity_p
    }).sort_values(
        "f_score",
        ascending=False
    )

    activity_importance.to_csv(
        f"{OUTPUT_DIR}/{activity.lower().replace('_data', '')}_feature_separation.csv",
        index=False
    )

    print("\nTop 10 features:")
    print(
        activity_importance.head(10).to_string(index=False)
    )

print("\nSaved analysis files in:", OUTPUT_DIR)
print("\nFEATURE SEPARATION ANALYSIS COMPLETED")
