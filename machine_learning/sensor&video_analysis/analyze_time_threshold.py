
import pandas as pd

path = (
    "results/video_gait_10_index_pilot/"
    "sequence_quality_report.csv"
)

df = pd.read_csv(path)

print("\n========== TIME-BASED THRESHOLD AUDIT ==========")

for seconds in [2, 3]:
    df[f"pass_{seconds}s"] = (
        df["longest_interval_seconds"] >= seconds
    )

    print(f"\n========== MINIMUM {seconds} SECONDS ==========")

    print("\n1. RESULTS BY CLASS")

    result = (
        df.groupby(["category", "severity"])
        [f"pass_{seconds}s"]
        .agg(["sum", "count", "mean"])
    )

    result["pass_percentage"] = (
        result["mean"] * 100
    )

    print(
        result[
            ["sum", "count", "pass_percentage"]
        ].round(2).to_string()
    )

    print("\n2. RESULTS BY FPS")

    result = (
        df.groupby("fps")[f"pass_{seconds}s"]
        .agg(["sum", "count", "mean"])
    )

    result["pass_percentage"] = (
        result["mean"] * 100
    )

    print(
        result[
            ["sum", "count", "pass_percentage"]
        ].round(2).to_string()
    )

    print("\n3. RESULTS BY CLASS AND FPS")

    result = (
        df.groupby(
            ["category", "severity", "fps"]
        )[f"pass_{seconds}s"]
        .agg(["sum", "count", "mean"])
    )

    result["pass_percentage"] = (
        result["mean"] * 100
    )

    print(
        result[
            ["sum", "count", "pass_percentage"]
        ].round(2).to_string()
    )

    print("\n4. RESULTS BY WALKING DIRECTION")

    result = (
        df.groupby("sequence")[f"pass_{seconds}s"]
        .agg(["sum", "count", "mean"])
    )

    result["pass_percentage"] = (
        result["mean"] * 100
    )

    print(
        result[
            ["sum", "count", "pass_percentage"]
        ].round(2).to_string()
    )

print("\nTime-based audit completed.")
