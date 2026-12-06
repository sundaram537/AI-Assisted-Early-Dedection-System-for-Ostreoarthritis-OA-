
import pandas as pd
import ast

file_path = r"datasets\raw\Augmented_file.csv"

df = pd.read_csv(file_path)

patient = df[
    (df["Name"] == "Patient 4") &
    (df["label"] == "Walking_Data")
]

print("Patient 4 walking records:", len(patient))

if patient.empty:
    print("No matching augmented records found.")
else:
    row = patient.iloc[0]

    print("\nPatient:", row["Name"])
    print("Gender:", row["Gender"])
    print("Age:", row["Age"])
    print("BMI:", row["BMI"])

    print("\nFirst 6 samples from each sensor channel:")

    for i in range(1, 13):
        values = ast.literal_eval(str(row[f"Data_{i}"]))
        print(f"Data_{i}: {values[:6]}")
