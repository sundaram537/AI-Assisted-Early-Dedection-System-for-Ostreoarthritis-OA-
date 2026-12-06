
import os
import ast
import numpy as np
import pandas as pd

RAW_DIR = r"datasets\raw"
OUTPUT_DIR = "results/raw_channel_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

FILES = {
    "Walking_Data": "Walking_Data.csv",
    "Climbing_Data": "Climbing_Data.csv"
}

all_records = []

print("Analyzing original raw sensor readings...")

for activity, filename in FILES.items():

    print("\nProcessing:", filename)

    df = pd.read_csv(
        os.path.join(RAW_DIR, filename)
    )

    for _, row in df.iterrows():

        participant = row["Name"]
        health_label = row["label"]

        for reading_index in range(1, 121):

            raw = row.get(f"Reading_{reading_index}")

            if pd.isna(raw):
                continue

            values = str(raw).split("|")

            if len(values) != 12:
                continue

            try:
                values = [float(v) for v in values]
            except ValueError:
                continue

            for channel_index, value in enumerate(values, start=1):

                all_records.append({
                    "participant": participant,
                    "activity": activity,
                    "health_label": health_label,
                    "reading": reading_index,
                    "channel": f"Data_{channel_index}",
                    "value": value
                })

raw_data = pd.DataFrame(all_records)

print("\n========== RAW DATA SUMMARY ==========")
print("Valid channel measurements:", len(raw_data))
print("Participants:", raw_data["participant"].nunique())

# Channel statistics.
statistics = (
    raw_data
    .groupby(["activity", "channel"])["value"]
    .agg([
        "count",
        "mean",
        "std",
        "min",
        "median",
        "max"
    ])
    .reset_index()
)

statistics.to_csv(
    f"{OUTPUT_DIR}/channel_statistics.csv",
    index=False
)

print("\n========== CHANNEL STATISTICS ==========")
print(statistics.to_string(index=False))

# Activity-wise channel comparison.
activity_means = (
    raw_data
    .groupby(["activity", "channel"])["value"]
    .mean()
    .unstack("activity")
)

activity_means.to_csv(
    f"{OUTPUT_DIR}/activity_channel_means.csv"
)

# Health-label channel comparison.
health_means = (
    raw_data
    .groupby(["health_label", "channel"])["value"]
    .mean()
    .unstack("health_label")
)

health_means.to_csv(
    f"{OUTPUT_DIR}/health_channel_means.csv"
)

print("\n========== HEALTH-LABEL CHANNEL MEANS ==========")
print(health_means.to_string())

# Save valid raw measurements for future investigation.
raw_data.to_csv(
    f"{OUTPUT_DIR}/valid_raw_channel_measurements.csv",
    index=False
)

print("\nSaved results in:", OUTPUT_DIR)
print("\nRAW CHANNEL ANALYSIS COMPLETED")
