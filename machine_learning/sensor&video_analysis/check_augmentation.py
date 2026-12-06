
import pandas as pd
import ast
import numpy as np

base = "datasets/raw/"

augmented = pd.read_csv(base + "Augmented_file.csv")

for activity, filename in [
    ("Walking_Data", "Walking_Data.csv"),
    ("Climbing_Data", "Climbing_Data.csv")
]:
    raw = pd.read_csv(base + filename)

    original = raw[raw["Name"] == "Patient 1"].iloc[0]

    records = augmented[augmented["Name"] == "Patient 1"]
    records = records[records["label"] == activity]

    first_augmented = records.iloc[0]

    print("\nActivity:", activity)

    for i in range(1, 13):

        # Extract channel i from all 120 original readings
        y = np.array([
            float(str(original[f"Reading_{j}"]).split("|")[i - 1])
            for j in range(1, 121)
        ])

        # Extract corresponding augmented channel
        x = np.array(
            ast.literal_eval(first_augmented[f"Data_{i}"])
        )

        print(
            f"Data_{i}:",
            "MATCH" if np.array_equal(x, y) else "DIFFERENT"
        )

        print("  Original first 5:", y[:5])
        print("  Augmented first 5:", x[:5])
