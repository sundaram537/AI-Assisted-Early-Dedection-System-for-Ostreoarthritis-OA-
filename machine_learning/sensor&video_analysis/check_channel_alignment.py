
import pandas as pd
import ast
import numpy as np
from collections import Counter

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

patient = df[
    (df["Name"] == "Patient 4") &
    (df["label"] == "Walking_Data")
].reset_index(drop=True)

length_counts = Counter()
mismatched_records = []

for index, row in patient.iterrows():
    channel_lengths = []

    for channel in range(1, 13):
        values = ast.literal_eval(str(row[f"Data_{channel}"]))
        channel_lengths.append(len(values))

    length_counts.update([tuple(channel_lengths)])

    if len(set(channel_lengths)) != 1:
        mismatched_records.append(
            (index + 1, channel_lengths)
        )

print("========== CHANNEL ALIGNMENT ==========")
print("Records checked:", len(patient))
print("Records with different channel lengths:", len(mismatched_records))

for record in mismatched_records[:10]:
    print("Record:", record[0], "Lengths:", record[1])

print("\n========== SEQUENCE LENGTH DISTRIBUTION ==========")

sequence_lengths = Counter()

for _, row in patient.iterrows():
    values = ast.literal_eval(str(row["Data_1"]))
    sequence_lengths[len(values)] += 1

for length, count in sorted(sequence_lengths.items()):
    print(f"Length {length}: {count} records")

print("\n========== EXTREME VALUE POSITIONS ==========")

for index in range(min(3, len(patient))):
    row = patient.iloc[index]
    values = np.array(
        ast.literal_eval(str(row["Data_9"])),
        dtype=float
    )

    positions = np.where(np.abs(values) > 1_000_000)[0]

    print(f"Record {index + 1}:")
    print("Sequence length:", len(values))
    print("Extreme-value positions (zero-based):", positions.tolist())
    print("Extreme values:", values[positions].tolist())

    zero_positions = np.where(values == 0)[0]
    print("Zero positions (first 20):", zero_positions[:20].tolist())
