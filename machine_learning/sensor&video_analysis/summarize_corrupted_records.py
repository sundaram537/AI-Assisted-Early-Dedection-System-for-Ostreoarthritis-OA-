
import pandas as pd
import ast
import numpy as np

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

affected = []

for index, row in df.iterrows():
    problems = []

    for channel in range(1, 13):
        values = np.asarray(
            ast.literal_eval(str(row[f"Data_{channel}"])),
            dtype=float
        )

        positions = np.where(np.abs(values) > 1_000_000)[0]

        if len(positions) > 0:
            problems.append({
                "channel": f"Data_{channel}",
                "positions": positions.tolist(),
                "values": values[positions].tolist()
            })

    if problems:
        affected.append({
            "participant": row["Name"],
            "activity": row["label"],
            "record_number": index + 1,
            "sequence_length": len(
                ast.literal_eval(str(row["Data_1"]))
            ),
            "problems": problems
        })

print("========== CORRUPTED RECORD SUMMARY ==========")
print("Total affected records:", len(affected))

participants = sorted(
    set(item["participant"] for item in affected),
    key=lambda name: int(name.split()[-1])
)

print("Affected participants:", len(participants))
print("\n========== PARTICIPANT-WISE DETAILS ==========")

for participant in participants:
    records = [
        item for item in affected
        if item["participant"] == participant
    ]

    print(f"\n{participant}: {len(records)} affected records")

    for item in records:
        print(
            f"  Record {item['record_number']}, "
            f"Activity={item['activity']}, "
            f"Length={item['sequence_length']}, "
            f"Problems={item['problems']}"
        )

print("\n========== ACTIVITY SUMMARY ==========")

print(
    pd.Series(
        [item["activity"] for item in affected]
    ).value_counts().to_string()
)
