
import pandas as pd

file = "datasets/processed/sensor_train.csv"
df = pd.read_csv(file)

participants = (
    df.groupby("Name")
    .agg(
        age_values=("Age", lambda x: sorted(x.unique())),
        bmi_values=("BMI", lambda x: sorted(x.unique())),
        labels=("health_label", lambda x: sorted(x.unique())),
        activities=("activity", lambda x: sorted(x.unique()))
    )
    .reset_index()
)

print("\n========== PARTICIPANT DEMOGRAPHIC CONSISTENCY ==========")

age_conflicts = participants[
    participants["age_values"].apply(len) > 1
]

bmi_conflicts = participants[
    participants["bmi_values"].apply(len) > 1
]

label_conflicts = participants[
    participants["labels"].apply(len) > 1
]

print("Total participants:", len(participants))
print("Participants with inconsistent Age:", len(age_conflicts))
print("Participants with inconsistent BMI:", len(bmi_conflicts))
print("Participants with conflicting health labels:", len(label_conflicts))

if len(age_conflicts):
    print("\nAge inconsistencies:")
    print(age_conflicts.to_string(index=False))

if len(bmi_conflicts):
    print("\nBMI inconsistencies:")
    print(bmi_conflicts.to_string(index=False))

if len(label_conflicts):
    print("\nLabel inconsistencies:")
    print(label_conflicts.to_string(index=False))

participants.to_csv(
    "results/demographic_label_audit/participant_consistency.csv",
    index=False
)

print("\nAudit saved.")
