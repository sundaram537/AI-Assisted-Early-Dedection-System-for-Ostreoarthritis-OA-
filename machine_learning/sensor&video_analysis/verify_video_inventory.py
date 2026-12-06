
import pandas as pd
import os

inventory_path = "outputs/pose_participant_inventory.csv"

df = pd.read_csv(inventory_path)

columns = ["sequence_01", "sequence_02"]

print("\n========== VIDEO INVENTORY VERIFICATION ==========")

total = 0
existing = 0
missing = []

for _, row in df.iterrows():

    for col in columns:

        path = row[col]

        if pd.isna(path) or str(path).strip() == "":
            continue

        total += 1

        if os.path.isfile(str(path)):
            existing += 1
        else:
            missing.append(str(path))

print("Inventory records:", len(df))
print("Video paths checked:", total)
print("Existing videos:", existing)
print("Missing videos:", len(missing))

if missing:
    print("\nMissing video paths:")
    for path in missing[:20]:
        print(path)

print("\nFirst 5 inventory entries:")
print(df.head()[columns].to_string(index=False))

print("\nVerification completed.")
