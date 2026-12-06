
import os
import numpy as np
import pandas as pd

BASE_DIR = "results/video_gait_full_inventory"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "independent_gait_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "recording_protocol_overlap"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

df["fps"] = pd.to_numeric(df["fps"], errors="coerce")
df["total_frames"] = pd.to_numeric(
    df["total_frames"], errors="coerce"
)

df["duration_seconds"] = (
    df["total_frames"] / df["fps"].replace(0, np.nan)
)

df["severity"] = df["severity"].astype(str).str.strip()

df["binary_label"] = np.where(
    df["severity"] == "Healthy",
    "Healthy",
    "KOA"
)

df["group_id"] = (
    df["category"].astype(str) + "_"
    + df["severity"].astype(str) + "_"
    + df["participant_id"].astype(str)
)

# Use all successfully extracted video records.
df = df[
    df["severity"].isin(
        ["Healthy", "Early", "Moderate", "Severe"]
    )
].copy()

print("=" * 85)
print("RECORDING PROTOCOL OVERLAP AUDIT")
print("=" * 85)

# ---------------------------------------------------------
# 1. FPS DISTRIBUTION
# ---------------------------------------------------------

print("\n1. FPS DISTRIBUTION BY SEVERITY")
print("-" * 85)

fps_table = pd.crosstab(
    df["severity"],
    df["fps"],
    margins=True
)

print(fps_table.to_string())

fps_table.to_csv(
    os.path.join(OUTPUT_DIR, "fps_by_severity.csv")
)

# ---------------------------------------------------------
# 2. FPS DISTRIBUTION BY BINARY LABEL
# ---------------------------------------------------------

print("\n2. FPS DISTRIBUTION BY BINARY LABEL")
print("-" * 85)

binary_fps = pd.crosstab(
    df["binary_label"],
    df["fps"],
    margins=True
)

print(binary_fps.to_string())

binary_fps.to_csv(
    os.path.join(OUTPUT_DIR, "fps_by_binary_label.csv")
)

# ---------------------------------------------------------
# 3. DURATION STATISTICS
# ---------------------------------------------------------

print("\n3. DURATION STATISTICS BY SEVERITY")
print("-" * 85)

duration_summary = (
    df.groupby("severity")["duration_seconds"]
    .agg(
        count="count",
        mean="mean",
        std="std",
        min="min",
        q25=lambda x: x.quantile(0.25),
        median="median",
        q75=lambda x: x.quantile(0.75),
        max="max"
    )
    .round(3)
)

print(duration_summary)

duration_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "duration_by_severity.csv"
    )
)

# ---------------------------------------------------------
# 4. DURATION STATISTICS BY BINARY LABEL AND FPS
# ---------------------------------------------------------

print("\n4. DURATION BY BINARY LABEL AND FPS")
print("-" * 85)

duration_by_protocol = (
    df.groupby(["fps", "binary_label"])["duration_seconds"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        min="min",
        max="max"
    )
    .round(3)
)

print(duration_by_protocol.to_string())

duration_by_protocol.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "duration_by_fps_and_label.csv"
    )
)

# ---------------------------------------------------------
# 5. EXACT FPS OVERLAP
# ---------------------------------------------------------

print("\n5. EXACT FPS OVERLAP")
print("-" * 85)

for fps_value in sorted(df["fps"].dropna().unique()):

    subset = df[df["fps"] == fps_value]

    healthy = subset[
        subset["binary_label"] == "Healthy"
    ]

    koa = subset[
        subset["binary_label"] == "KOA"
    ]

    print(
        f"\nFPS: {fps_value} | "
        f"Healthy videos: {len(healthy)} | "
        f"KOA videos: {len(koa)} | "
        f"Healthy groups: {healthy['group_id'].nunique()} | "
        f"KOA groups: {koa['group_id'].nunique()}"
    )

    if len(healthy) and len(koa):

        h_min = healthy["duration_seconds"].min()
        h_max = healthy["duration_seconds"].max()

        k_min = koa["duration_seconds"].min()
        k_max = koa["duration_seconds"].max()

        overlap_min = max(h_min, k_min)
        overlap_max = min(h_max, k_max)

        print(
            f"Healthy duration range: {h_min:.2f}–{h_max:.2f} s"
        )

        print(
            f"KOA duration range: {k_min:.2f}–{k_max:.2f} s"
        )

        if overlap_min <= overlap_max:
            print(
                f"Duration range overlap: "
                f"{overlap_min:.2f}–{overlap_max:.2f} s"
            )
        else:
            print("Duration ranges do not overlap.")

    else:
        print("No Healthy/KOA comparison possible at this FPS.")

# ---------------------------------------------------------
# 6. DURATION OVERLAP BY FPS
# ---------------------------------------------------------

print("\n6. DURATION OVERLAP BY FPS")
print("-" * 85)

overlap_rows = []

for fps_value in sorted(df["fps"].dropna().unique()):

    subset = df[df["fps"] == fps_value]

    healthy = subset[
        subset["binary_label"] == "Healthy"
    ]

    koa = subset[
        subset["binary_label"] == "KOA"
    ]

    if len(healthy) == 0 or len(koa) == 0:
        continue

    h_min = healthy["duration_seconds"].min()
    h_max = healthy["duration_seconds"].max()

    k_min = koa["duration_seconds"].min()
    k_max = koa["duration_seconds"].max()

    overlap_min = max(h_min, k_min)
    overlap_max = min(h_max, k_max)

    has_overlap = overlap_min <= overlap_max

    overlap_rows.append({

        "fps": fps_value,

        "healthy_videos": len(healthy),
        "koa_videos": len(koa),

        "healthy_groups": healthy["group_id"].nunique(),
        "koa_groups": koa["group_id"].nunique(),

        "healthy_min_duration": h_min,
        "healthy_max_duration": h_max,

        "koa_min_duration": k_min,
        "koa_max_duration": k_max,

        "duration_overlap": has_overlap,

        "overlap_min": overlap_min if has_overlap else np.nan,
        "overlap_max": overlap_max if has_overlap else np.nan

    })

overlap_df = pd.DataFrame(overlap_rows)

print(
    overlap_df.round(3).to_string(index=False)
    if not overlap_df.empty
    else "No exact FPS overlap between the two labels."
)

overlap_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "fps_duration_overlap.csv"
    ),
    index=False
)

# ---------------------------------------------------------
# 7. SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 85)
print("OVERLAP AUDIT COMPLETED")
print("=" * 85)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nFiles generated:")
print("1. fps_by_severity.csv")
print("2. fps_by_binary_label.csv")
print("3. duration_by_severity.csv")
print("4. duration_by_fps_and_label.csv")
print("5. fps_duration_overlap.csv")
