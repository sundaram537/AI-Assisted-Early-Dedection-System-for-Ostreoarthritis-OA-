
import pandas as pd
import numpy as np

path = "results/gait_feature_pilot/participant_001_frame_angles.csv"

df = pd.read_csv(path)

FPS = 50

print("\n========== BILATERAL VALID FRAME ANALYSIS ==========")

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence].reset_index(drop=True)

    left_valid = data["left_knee_angle"].notna().to_numpy()
    right_valid = data["right_knee_angle"].notna().to_numpy()

    both_valid = left_valid & right_valid

    valid_indices = np.where(both_valid)[0]

    print("\n====================================")
    print("SEQUENCE:", sequence)
    print("====================================")

    print("Total frames:", len(data))
    print("Both knees valid:", len(valid_indices))
    print("Both knees valid percentage:",
          round(100 * both_valid.mean(), 2), "%")

    # Find continuous intervals where both knees are valid
    runs = []
    start = None

    for i, valid in enumerate(both_valid):

        if valid and start is None:
            start = i

        elif not valid and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append((start, len(both_valid) - 1))

    print("\nContinuous bilateral valid intervals:")

    for start, end in runs:

        frames = end - start + 1
        duration = frames / FPS

        print(
            f"Frames {start}-{end} | "
            f"{frames} frames | "
            f"{duration:.2f} seconds"
        )

    if runs:
        longest = max(runs, key=lambda x: x[1] - x[0] + 1)

        print("\nLongest continuous interval:")
        print("Start frame:", longest[0])
        print("End frame:", longest[1])
        print(
            "Duration:",
            round((longest[1] - longest[0] + 1) / FPS, 2),
            "seconds"
        )

print("\nBilateral analysis completed.")
