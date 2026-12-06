
import pandas as pd
import numpy as np

path = "results/gait_feature_pilot/participant_001_frame_angles.csv"

df = pd.read_csv(path)

print("\n========== MISSING FRAME POSITIONS ==========")

for sequence in df["sequence"].unique():

    data = df[df["sequence"] == sequence].reset_index(drop=True)

    print("\n====================================")
    print("SEQUENCE:", sequence)
    print("====================================")

    for side in ["left", "right"]:

        col = side + "_knee_angle"

        missing = data[col].isna().to_numpy()

        runs = []
        start = None

        for i, value in enumerate(missing):

            if value and start is None:
                start = i

            elif not value and start is not None:
                runs.append((start, i - 1))
                start = None

        if start is not None:
            runs.append((start, len(missing) - 1))

        print("\n", side.upper(), "KNEE")

        for start, end in runs:

            duration = (end - start + 1) / 50

            print(
                f"Frames {start}-{end} | "
                f"Duration: {duration:.2f} seconds"
            )

        valid_indices = np.where(~missing)[0]

        if len(valid_indices):
            print("First valid frame:", valid_indices[0])
            print("Last valid frame:", valid_indices[-1])

print("\nInspection completed.")
