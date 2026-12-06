
import pandas as pd

base = "datasets/raw/"

for activity, filename in [
    ("Walking_Data", "Walking_Data.csv"),
    ("Climbing_Data", "Climbing_Data.csv")
]:
    raw = pd.read_csv(base + filename)

    print("\n==========", activity, "==========")

    problems = 0

    for _, row in raw.iterrows():

        for j in range(1, 121):

            value = str(row[f"Reading_{j}"]).split("|")

            if len(value) != 12:
                print(
                    "Participant:", row["Name"],
                    "| Reading:", j,
                    "| Number of values:", len(value),
                    "| Content:", row[f"Reading_{j}"]
                )
                problems += 1

    print("Total problematic readings:", problems)
