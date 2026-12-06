
import pandas as pd
import ast
import numpy as np
from collections import Counter

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

channels = [f"Data_{i}" for i in range(1, 13)]

print("========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("Participants:", df["Name"].nunique())
print("Activities:", df["label"].unique())

print("\nRecords per activity:")
print(df["label"].value_counts().to_string())

print("\nRecords per participant and activity:")
print("Minimum:", df.groupby(["Name", "label"]).size().min())
print("Maximum:", df.groupby(["Name", "label"]).size().max())

length_distribution = Counter()
length_mismatch_records = []
extreme_records = []
zero_records = []
invalid_records = []

for index, row in df.iterrows():
    channel_lengths = []
    record_extremes = []
    record_zeros = 0

    try:
        for channel in channels:
            values = np.asarray(
                ast.literal_eval(str(row[channel])),
                dtype=float
            )

            channel_lengths.append(len(values))

            if not np.all(np.isfinite(values)):
                invalid_records.append(
                    (index, row["Name"], row["label"], channel)
                )

            if np.any(np.abs(values) > 1_000_000):
                record_extremes.append(channel)

            record_zeros += int(np.sum(values == 0))

        if len(set(channel_lengths)) != 1:
            length_mismatch_records.append(
                (index, row["Name"], row["label"], channel_lengths)
            )
        else:
            length_distribution[channel_lengths[0]] += 1

        if record_extremes:
            extreme_records.append(
                (index, row["Name"], row["label"], record_extremes)
            )

        if record_zeros > 0:
            zero_records.append(
                (index, row["Name"], row["label"], record_zeros)
            )

    except Exception as error:
        invalid_records.append(
            (index, row["Name"], row["label"], str(error))
        )

print("\n========== SEQUENCE LENGTH DISTRIBUTION ==========")

for length, count in sorted(length_distribution.items()):
    print(f"{length} samples: {count} records")

print("\n========== DATA QUALITY SUMMARY ==========")
print("Records with channel length mismatch:", len(length_mismatch_records))
print("Records with extreme values:", len(extreme_records))
print("Records containing zeros:", len(zero_records))
print("Records with invalid data:", len(invalid_records))

print("\n========== FIRST 30 EXTREME-VALUE RECORDS ==========")

for item in extreme_records[:30]:
    print(item)

print("\n========== FIRST 20 CHANNEL MISMATCHES ==========")

for item in length_mismatch_records[:20]:
    print(item)

print("\n========== FIRST 20 INVALID RECORDS ==========")

for item in invalid_records[:20]:
    print(item)

print("\n========== AUDIT COMPLETED ==========")
