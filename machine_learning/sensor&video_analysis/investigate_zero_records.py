
import pandas as pd
import ast
import numpy as np
import os

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

# Channels with the particularly structured zero pattern
channels = [4, 5, 6, 7, 8, 9, 10, 11, 12]

details = []

for _, row in df.iterrows():

    for channel in channels:

        values = np.asarray(
            ast.literal_eval(str(row[f"Data_{channel}"])),
            dtype=float
        )

        positions = np.where(values == 0)[0]

        if len(positions) == 0:
            continue

        leading = 0
        for value in values:
            if value == 0:
                leading += 1
            else:
                break

        trailing = 0
        for value in values[::-1]:
            if value == 0:
                trailing += 1
            else:
                break

        details.append({
            "participant": row["Name"],
            "activity": row["label"],
            "channel": f"Data_{channel}",
            "sequence_length": len(values),
            "zero_count": len(positions),
            "leading_zeros": leading,
            "trailing_zeros": trailing,
            "interior_zeros": max(
                0, len(positions) - leading - trailing
            ),
            "zero_positions": ",".join(
                map(str, positions.tolist())
            )
        })

report = pd.DataFrame(details)

print("========== ZERO RECORD SUMMARY ==========")

print("\nRecords containing zeros by activity and channel:")

summary = (
    report.groupby(["activity", "channel"])
    .agg(
        records=("participant", "count"),
        total_zeros=("zero_count", "sum")
    )
    .reset_index()
)

print(summary.to_string(index=False))

print("\n========== STRUCTURED CHANNEL DETAILS ==========")

structured = report[
    report["channel"].isin(
        ["Data_7", "Data_8", "Data_9", "Data_11"]
    )
]

print(
    structured[
        [
            "participant",
            "activity",
            "channel",
            "sequence_length",
            "zero_count",
            "leading_zeros",
            "interior_zeros",
            "zero_positions"
        ]
    ].to_string(index=False)
)

os.makedirs("outputs", exist_ok=True)

report.to_csv(
    r"outputs\zero_record_details.csv",
    index=False
)

summary.to_csv(
    r"outputs\zero_record_summary.csv",
    index=False
)

print("\nReports saved:")
print("outputs/zero_record_details.csv")
print("outputs/zero_record_summary.csv")
