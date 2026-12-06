
import pandas as pd
import os

# Load cleaned augmented dataset
augmented = pd.read_csv(
    r"datasets\processed\Augmented_file_clean.csv"
)

# Load original raw datasets
walking = pd.read_csv(
    r"datasets\raw\Walking_Data.csv"
)

climbing = pd.read_csv(
    r"datasets\raw\Climbing_Data.csv"
)

# Build participant + activity health-label mapping
walking_labels = walking[["Name", "label"]].copy()
walking_labels["activity"] = "Walking_Data"

climbing_labels = climbing[["Name", "label"]].copy()
climbing_labels["activity"] = "Climbing_Data"

raw_labels = pd.concat(
    [walking_labels, climbing_labels],
    ignore_index=True
)

raw_labels = raw_labels.rename(
    columns={"label": "health_label"}
)

# Check for duplicate participant/activity mappings
duplicates = raw_labels.duplicated(
    subset=["Name", "activity"]
)

if duplicates.any():
    print("ERROR: Duplicate participant/activity labels found.")
    print(raw_labels[duplicates].to_string(index=False))
    raise SystemExit

# Merge using participant AND activity
result = augmented.merge(
    raw_labels,
    left_on=["Name", "label"],
    right_on=["Name", "activity"],
    how="left",
    validate="many_to_one"
)

# Check missing health labels
missing = result["health_label"].isna().sum()

print("========== HEALTH LABEL MAPPING ==========")

print("Clean augmented records:", len(augmented))
print("Records after mapping:", len(result))
print("Missing health labels:", missing)

if missing > 0:
    print("\nRecords with missing labels:")
    print(
        result[result["health_label"].isna()][
            ["Name", "label"]
        ].drop_duplicates().to_string(index=False)
    )
    raise SystemExit

print("\nHealth label counts:")
print(result["health_label"].value_counts().to_string())

print("\nHealth label distribution by activity:")
print(
    pd.crosstab(
        result["label"],
        result["health_label"]
    ).to_string()
)

print("\nUnique participants:", result["Name"].nunique())

# Save labeled dataset
os.makedirs("datasets/processed", exist_ok=True)

output_file = (
    r"datasets\processed\Augmented_file_labeled.csv"
)

result.to_csv(output_file, index=False)

print("\nLabeled dataset saved to:")
print(output_file)
