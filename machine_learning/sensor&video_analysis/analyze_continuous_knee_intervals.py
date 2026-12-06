
import pandas as pd
import numpy as np

INPUT_FILE = (
    "results/gait_feature_pilot/"
    "participant_001_frame_angles.csv"
)

OUTPUT_FILE = (
    "results/gait_feature_pilot/"
    "participant_001_continuous_intervals.csv"
)

MIN_DURATION_SECONDS = 2.0

df = pd.read_csv(INPUT_FILE)

# Sort frames separately for each sequence
df = df.sort_values(["sequence", "frame"]).copy()


def find_valid_intervals(group, column, fps):
    """
    Find continuous valid intervals.

    A valid interval requires:
    - A non-missing knee angle
    - Consecutive frame numbers
    """

    valid = (
        group[column].notna()
        & np.isfinite(group[column])
    ).to_numpy()

    frames = group["frame"].to_numpy()

    intervals = []
    start = None
    previous_frame = None

    for i, is_valid in enumerate(valid):

        current_frame = frames[i]

        if is_valid:

            if (
                start is None
                or previous_frame is None
                or current_frame != previous_frame + 1
            ):
                if start is not None:
                    intervals.append((start, previous_frame))

                start = current_frame

            previous_frame = current_frame

        else:

            if start is not None:
                intervals.append((start, previous_frame))

            start = None
            previous_frame = None

    if start is not None:
        intervals.append((start, previous_frame))

    results = []

    for start_frame, end_frame in intervals:

        frame_count = end_frame - start_frame + 1
        duration = frame_count / fps

        results.append({
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_count": frame_count,
            "duration_seconds": duration
        })

    return results


all_results = []

for sequence, group in df.groupby("sequence"):

    group = group.sort_values("frame").reset_index(drop=True)

    # Estimate FPS from frame timestamps
    time_differences = (
        group["time_seconds"].diff().dropna()
    )

    fps = 1.0 / time_differences.median()

    print("\n===================================")
    print("SEQUENCE:", sequence)
    print("Estimated FPS:", round(fps, 2))
    print("===================================")

    left_intervals = find_valid_intervals(
        group, "left_knee_angle", fps
    )

    right_intervals = find_valid_intervals(
        group, "right_knee_angle", fps
    )

    bilateral_valid = (
        group["left_knee_angle"].notna()
        & group["right_knee_angle"].notna()
    )

    bilateral_group = group.copy()

    bilateral_group["both_valid"] = bilateral_valid

    # Find bilateral intervals using the same logic
    bilateral_intervals = []

    frames = bilateral_group["frame"].to_numpy()
    valid = bilateral_group["both_valid"].to_numpy()

    start = None
    previous_frame = None

    for i, is_valid in enumerate(valid):

        current_frame = frames[i]

        if is_valid:

            if (
                start is None
                or previous_frame is None
                or current_frame != previous_frame + 1
            ):
                if start is not None:
                    bilateral_intervals.append((start, previous_frame))

                start = current_frame

            previous_frame = current_frame

        else:

            if start is not None:
                bilateral_intervals.append((start, previous_frame))

            start = None
            previous_frame = None

    if start is not None:
        bilateral_intervals.append((start, previous_frame))

    bilateral_results = []

    for start_frame, end_frame in bilateral_intervals:

        count = end_frame - start_frame + 1

        bilateral_results.append({
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_count": count,
            "duration_seconds": count / fps
        })

    for name, intervals in [
        ("LEFT", left_intervals),
        ("RIGHT", right_intervals),
        ("BILATERAL", bilateral_results)
    ]:

        intervals = sorted(
            intervals,
            key=lambda x: x["frame_count"],
            reverse=True
        )

        print(f"\n{name} KNEE")

        print("Number of valid intervals:", len(intervals))

        if intervals:

            print("Longest intervals:")

            for interval in intervals[:5]:
                print(interval)

            longest = intervals[0]

            passed = (
                longest["duration_seconds"]
                >= MIN_DURATION_SECONDS
            )

            print(
                "Two-second requirement:",
                "PASS" if passed else "FAIL"
            )

            all_results.append({
                "sequence": sequence,
                "knee": name,
                "interval_count": len(intervals),
                "longest_frames": longest["frame_count"],
                "longest_duration_seconds":
                    longest["duration_seconds"],
                "passes_two_seconds": passed
            })

        else:

            print("No valid interval found.")

            all_results.append({
                "sequence": sequence,
                "knee": name,
                "interval_count": 0,
                "longest_frames": 0,
                "longest_duration_seconds": 0,
                "passes_two_seconds": False
            })


result_df = pd.DataFrame(all_results)

result_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== FINAL SUMMARY ==========")

print(
    result_df[
        [
            "sequence",
            "knee",
            "interval_count",
            "longest_frames",
            "longest_duration_seconds",
            "passes_two_seconds"
        ]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)
