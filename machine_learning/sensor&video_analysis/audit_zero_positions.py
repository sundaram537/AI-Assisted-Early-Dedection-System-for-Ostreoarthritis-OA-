
import pandas as pd
import ast
import numpy as np

df = pd.read_csv(r"datasets\raw\Augmented_file.csv")

results = []

for channel in range(1, 13):
    total_values = 0
    total_zeros = 0
    records_with_zeros = 0
    leading_zeros = 0
    trailing_zeros = 0
    interior_zeros = 0

    for _, row in df.iterrows():
        values = np.asarray(
            ast.literal_eval(str(row[f"Data_{channel}"])),
            dtype=float
        )

        zero_positions = np.where(values == 0)[0]

        total_values += len(values)
        total_zeros += len(zero_positions)

        if len(zero_positions) > 0:
            records_with_zeros += 1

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

        leading_zeros += leading
        trailing_zeros += trailing
        interior_zeros += max(
            0, len(zero_positions) - leading - trailing
        )

    results.append({
        "channel": f"Data_{channel}",
        "total_values": total_values,
        "zero_values": total_zeros,
        "records_with_zeros": records_with_zeros,
        "leading_zeros": leading_zeros,
        "trailing_zeros": trailing_zeros,
        "interior_zeros": interior_zeros
    })

report = pd.DataFrame(results)

print("========== ZERO POSITION AUDIT ==========")
print(report.to_string(index=False))

report.to_csv(
    r"outputs\zero_position_audit.csv",
    index=False
)

print("\nReport saved to outputs/zero_position_audit.csv")
