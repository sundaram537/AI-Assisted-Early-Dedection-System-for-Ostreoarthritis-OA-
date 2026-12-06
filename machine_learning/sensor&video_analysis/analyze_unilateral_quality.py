
import pandas as pd

path = (
    "results/video_gait_10_index_pilot/"
    "sequence_quality_report.csv"
)

df = pd.read_csv(path)

# Two-second minimum, converted to frames
df["minimum_frames"] = (df["fps"] * 2).round()

# Estimate the maximum possible continuous interval
# for each knee using the available valid-frame counts.
#
# NOTE:
# These counts are NOT the actual longest unilateral
# continuous intervals. They only indicate whether
# enough valid frames exist in total.

df["left_total_2s"] = (
    df["left_valid_frames"] >= df["minimum_frames"]
)

df["right_total_2s"] = (
    df["right_valid_frames"] >= df["minimum_frames"]
)

df["bilateral_2s"] = (
    df["longest_interval_seconds"] >= 2
)

print("\n========== UNILATERAL QUALITY AUDIT ==========")

print("\n1. LEFT KNEE: TOTAL VALID FRAME TEST")

print(
    df.groupby(["category", "severity"])
    ["left_total_2s"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\n2. RIGHT KNEE: TOTAL VALID FRAME TEST")

print(
    df.groupby(["category", "severity"])
    ["right_total_2s"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\n3. BILATERAL CONTINUOUS INTERVAL TEST")

print(
    df.groupby(["category", "severity"])
    ["bilateral_2s"]
    .agg(["sum", "count", "mean"])
    .to_string()
)

print("\n4. VIDEOS WITH ENOUGH TOTAL FRAMES IN BOTH KNEES")

print(
    df[
        df["left_total_2s"] &
        df["right_total_2s"] &
        ~df["bilateral_2s"]
    ][
        [
            "participant_id",
            "category",
            "severity",
            "sequence",
            "fps",
            "left_valid_frames",
            "right_valid_frames",
            "longest_interval_seconds"
        ]
    ].to_string(index=False)
)

print("\nAudit completed.")
