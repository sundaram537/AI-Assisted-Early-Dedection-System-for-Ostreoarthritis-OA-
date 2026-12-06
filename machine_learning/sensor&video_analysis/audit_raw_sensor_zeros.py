
import pandas as pd
import numpy as np

files = [
    ("Walking_Data", r"datasets\raw\Walking_Data.csv"),
    ("Climbing_Data", r"datasets\raw\Climbing_Data.csv")
]

for activity, filepath in files:

    df = pd.read_csv(filepath)

    zero_counts = np.zeros(12, dtype=int)
    numeric_counts = np.zeros(12, dtype=int)
    malformed_cells = 0

    for _, row in df.iterrows():

        for reading_number in range(1, 121):

            cell = row[f"Reading_{reading_number}"]
            values = str(cell).split("|")

            if len(values) != 12:
                malformed_cells += 1

            for position, value in enumerate(values[:12]):

                try:
                    number = float(value)
                    numeric_counts[position] += 1

                    if number == 0:
                        zero_counts[position] += 1

                except (ValueError, TypeError):
                    continue

    print("\n==========", activity, "==========")
    print("Malformed reading cells:", malformed_cells)

    print("\nOriginal raw sensor zero counts:")

    for i in range(12):
        print(
            f"Position {i + 1}: "
            f"zeros = {zero_counts[i]}, "
            f"numeric values = {numeric_counts[i]}"
        )
