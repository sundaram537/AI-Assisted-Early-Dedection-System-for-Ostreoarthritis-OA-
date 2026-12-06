
import pandas as pd
import ast
import numpy as np

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

patient = df[
    (df["Name"] == "Patient 4") &
    (df["label"] == "Walking_Data")
]

print("Total records:", len(patient))

print("\n========== CHANNEL-WISE AUDIT ==========")

for channel in range(1, 13):
    column = f"Data_{channel}"
    all_values = []

    for value in patient[column]:
        readings = ast.literal_eval(str(value))
        all_values.extend(readings)

    values = np.array(all_values, dtype=float)

    print(
        f"{column}: "
        f"Total={len(values)}, "
        f"Zeros={np.sum(values == 0)}, "
        f"Values above 1 million={np.sum(np.abs(values) > 1_000_000)}, "
        f"Min={np.min(values):.3f}, "
        f"Max={np.max(values):.3f}"
    )

print("\n========== FIRST RECORD: SAMPLE POSITIONS ==========")

first = patient.iloc[0]

for channel in range(1, 13):
    values = ast.literal_eval(str(first[f"Data_{channel}"]))
    print(f"Data_{channel}, samples 1-6: {values[:6]}")
