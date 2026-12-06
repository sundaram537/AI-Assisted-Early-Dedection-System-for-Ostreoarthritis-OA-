
import pandas as pd
import os

walking = pd.read_csv("datasets/raw/Walking_Data.csv")
climbing = pd.read_csv("datasets/raw/Climbing_Data.csv")

walking["Name"] = walking["Name"].astype(str).str.strip()
climbing["Name"] = climbing["Name"].astype(str).str.strip()

w = walking.set_index("Name")
c = climbing.set_index("Name")

common = sorted(set(w.index) & set(c.index))

report = []

for name in common:
    age_bad = w.loc[name, "Age"] != c.loc[name, "Age"]
    bmi_bad = w.loc[name, "BMI"] != c.loc[name, "BMI"]
    label_bad = w.loc[name, "label"] != c.loc[name, "label"]

    report.append({
        "Name": name,
        "age_mismatch": age_bad,
        "bmi_mismatch": bmi_bad,
        "label_mismatch": label_bad,
        "walking_age": w.loc[name, "Age"],
        "climbing_age": c.loc[name, "Age"],
        "walking_bmi": w.loc[name, "BMI"],
        "climbing_bmi": c.loc[name, "BMI"],
        "walking_label": w.loc[name, "label"],
        "climbing_label": c.loc[name, "label"]
    })

df = pd.DataFrame(report)

print("\n========== SOURCE QUALITY SUMMARY ==========")
print("Common participants:", len(df))
print("Age mismatches:", df["age_mismatch"].sum())
print("BMI mismatches:", df["bmi_mismatch"].sum())
print("Label mismatches:", df["label_mismatch"].sum())

print("\n========== OVERLAPPING QUALITY ISSUES ==========")

print(
    pd.crosstab(
        df["age_mismatch"],
        df["label_mismatch"],
        rownames=["Age mismatch"],
        colnames=["Label mismatch"]
    )
)

print("\nParticipants with any metadata/label mismatch:")

affected = df[
    df[
        ["age_mismatch", "bmi_mismatch", "label_mismatch"]
    ].any(axis=1)
]

print("Affected participants:", len(affected))
print("Unaffected participants:", len(df) - len(affected))

os.makedirs("results/sensor_source_quality", exist_ok=True)

df.to_csv(
    "results/sensor_source_quality/participant_quality_report.csv",
    index=False
)

affected.to_csv(
    "results/sensor_source_quality/affected_participants.csv",
    index=False
)

print("\nReports saved in results/sensor_source_quality")
print("SOURCE QUALITY REPORT COMPLETED")
