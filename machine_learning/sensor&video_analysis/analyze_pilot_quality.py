
import pandas as pd

path = (
    "results/video_gait_10_index_pilot/"
    "sequence_quality_report.csv"
)

df = pd.read_csv(path)

print("\n========== PILOT QUALITY AUDIT ==========")

print("\n1. SUCCESS / FAILURE BY CATEGORY")

print(
    pd.crosstab(
        [df["category"], df["severity"]],
        df["status"]
    )
)

print("\n2. SUCCESS / FAILURE BY WALKING DIRECTION")

print(
    pd.crosstab(
        df["sequence"],
        df["status"]
    )
)

print("\n3. FAILURE REASONS")

failed = df[df["status"] == "FAILED"]

print(
    failed.groupby(
        ["category", "severity", "failure_reason"]
    ).size().to_string()
)

print("\n4. LONGEST BILATERAL INTERVAL BY CATEGORY")

print(
    df.groupby(
        ["category", "severity"]
    )["longest_interval_frames"].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2)
)

print("\n5. LONGEST BILATERAL INTERVAL BY DIRECTION")

print(
    df.groupby("sequence")[
        "longest_interval_frames"
    ].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2)
)

print("\nQuality audit completed.")
