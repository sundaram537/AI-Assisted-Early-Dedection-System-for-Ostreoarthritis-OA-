
import pandas as pd
import ast
import os

INPUT_FILE = r"datasets\raw\Augmented_file.csv"
OUTPUT_FILE = r"datasets\processed\Augmented_file_clean.csv"

df = pd.read_csv(INPUT_FILE)

# These channels have no genuine zero values in the
# successfully parsed original raw readings.
# Their repeated zeros identify incomplete sequences.
check_channels = [
    "Data_7",
    "Data_8",
    "Data_9",
    "Data_11"
]

exclude_indices = []

for index, row in df.iterrows():

    # The identified corruption affects Walking_Data only.
    if row["label"] != "Walking_Data":
        continue

    corrupted = False

    for channel in check_channels:

        values = ast.literal_eval(str(row[channel]))

        if any(float(value) == 0 for value in values):
            corrupted = True
            break

    if corrupted:
        exclude_indices.append(index)

clean_df = df.drop(index=exclude_indices).copy()

os.makedirs(
    r"datasets\processed",
    exist_ok=True
)

clean_df.to_csv(OUTPUT_FILE, index=False)

print("========== CLEAN DATASET REPORT ==========")

print("Original records:", len(df))
print("Excluded records:", len(exclude_indices))
print("Remaining records:", len(clean_df))

print("\nOriginal activity counts:")
print(df["label"].value_counts().to_string())

print("\nClean activity counts:")
print(clean_df["label"].value_counts().to_string())

print("\nExcluded participant count:")
print(
    df.loc[exclude_indices, "Name"].nunique()
)

print("\nClean dataset saved to:")
print(OUTPUT_FILE)
