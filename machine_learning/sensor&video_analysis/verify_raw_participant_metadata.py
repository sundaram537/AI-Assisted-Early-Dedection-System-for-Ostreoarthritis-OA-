
import pandas as pd

walking_file = "datasets/raw/Walking_Data.csv"
climbing_file = "datasets/raw/Climbing_Data.csv"

walking = pd.read_csv(walking_file)
climbing = pd.read_csv(climbing_file)

walking["activity"] = "Walking_Data"
climbing["activity"] = "Climbing_Data"

raw = pd.concat(
    [walking, climbing],
    ignore_index=True
)

raw["Name"] = raw["Name"].astype(str).str.strip()

print("\n========== RAW FILE METADATA AUDIT ==========")

print("Walking participants:", walking["Name"].nunique())
print("Climbing participants:", climbing["Name"].nunique())

print(
    "Participants present in both:",
    len(set(walking["Name"]) & set(climbing["Name"]))
)

metadata = (
    raw.groupby(["Name", "activity"])[["Age", "BMI", "label"]]
    .first()
    .reset_index()
)

pivot = metadata.pivot(
    index="Name",
    columns="activity",
    values=["Age", "BMI", "label"]
)

for column in ["Age", "BMI", "label"]:
    a = pivot[(column, "Walking_Data")]
    b = pivot[(column, "Climbing_Data")]

    mismatch = a.notna() & b.notna() & (a != b)

    print(f"\n{column} mismatches:", int(mismatch.sum()))

    if mismatch.any():
        print(
            pivot.loc[
                mismatch,
                [
                    (column, "Walking_Data"),
                    (column, "Climbing_Data")
                ]
            ].to_string()
        )

print("\n========== SPECIFIC PARTICIPANT CHECK ==========")

selected = [
    "Patient 105",
    "Patient 115",
    "Patient 116",
    "Patient 120",
    "Patient 126",
    "Patient 129",
    "Patient 150"
]

print(
    metadata[
        metadata["Name"].isin(selected)
    ].sort_values(["Name", "activity"]).to_string(index=False)
)

metadata.to_csv(
    "results/demographic_label_audit/raw_metadata_comparison.csv",
    index=False
)

print("\nSaved raw metadata comparison.")
print("RAW METADATA AUDIT COMPLETED")
