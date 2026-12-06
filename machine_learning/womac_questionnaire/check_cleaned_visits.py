
import pandas as pd

df = pd.read_csv("data/processed/cleaned_womac_long.csv")

print("\n========== CLEANED VISIT AUDIT ==========")

print("Total rows:", len(df))
print("Unique participants:", df["subjectkey"].nunique())

# Duplicate participant, knee and visit combinations
keys = ["subjectkey", "knee_side", "visit"]

duplicates = df[df.duplicated(subset=keys, keep=False)]

print("\n1. DUPLICATE PARTICIPANT-KNEE-VISIT RECORDS")
print("Duplicate rows:", len(duplicates))
print("Duplicate groups:", duplicates.groupby(keys).ngroups)

if len(duplicates):
    print("\nExamples:")
    print(
        duplicates[
            keys + ["interview_date", "answered_items",
                    "womac_total_current"]
        ].head(20).to_string(index=False)
    )

# Missing target scores in the cleaned assessment data
print("\n2. INCOMPLETE WOMAC TOTALS")
print("Missing WOMAC totals:",
      df["womac_total_current"].isna().sum())

# Number of records per visit
print("\n3. RECORDS PER VISIT")
print(df["visit"].value_counts().sort_index().to_string())

# Same participant/knee records with repeated visit numbers
print("\n4. REPEATED VISIT NUMBERS")

print(
    df.groupby(["subjectkey", "knee_side", "visit_number"])
      .size()
      .value_counts()
      .sort_index()
      .to_string()
)

print("\n========== AUDIT COMPLETED ==========")
