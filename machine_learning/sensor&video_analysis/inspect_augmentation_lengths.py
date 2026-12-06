
import pandas as pd
import ast
import numpy as np

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

patient = df[
    (df["Name"] == "Patient 4") &
    (df["label"] == "Walking_Data")
].reset_index(drop=True)

print("========== SEQUENCE LENGTHS ==========")

for channel in range(1, 13):
    lengths = [
        len(ast.literal_eval(str(value)))
        for value in patient[f"Data_{channel}"]
    ]

    print(
        f"Data_{channel}: "
        f"Minimum={min(lengths)}, "
        f"Maximum={max(lengths)}, "
        f"Unique lengths={sorted(set(lengths))}"
    )

print("\n========== RECORDS WITH EXTREME VALUES ==========")

for index, row in patient.iterrows():
    problems = []

    for channel in range(1, 13):
        values = np.array(
            ast.literal_eval(str(row[f"Data_{channel}"])),
            dtype=float
        )

        if np.any(np.abs(values) > 1_000_000):
            problems.append(f"Data_{channel}: extreme value")

    if problems:
        print(f"Record {index + 1}: {', '.join(problems)}")

print("\n========== RECORDS WITH MANY ZEROS ==========")

for index, row in patient.iterrows():
    zero_counts = {}

    for channel in range(1, 13):
        values = np.array(
            ast.literal_eval(str(row[f"Data_{channel}"])),
            dtype=float
        )

        count = int(np.sum(values == 0))

        if count >= 5:
            zero_counts[f"Data_{channel}"] = count

    if zero_counts:
        print(f"Record {index + 1}: {zero_counts}")
