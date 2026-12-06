
import pandas as pd

PATH = (
    "results/video_gait_full_inventory/"
    "participant_level_evaluation/"
    "participant_oof_predictions.csv"
)

df = pd.read_csv(PATH)

print("=" * 70)
print("PARTICIPANT-LEVEL PREDICTION ERROR ANALYSIS")
print("=" * 70)

for dataset in df["dataset"].unique():

    part = df[df["dataset"] == dataset].copy()

    print("\n" + "=" * 60)
    print("DATASET:", dataset)
    print("=" * 60)

    part["correct"] = (
        part["actual"] == part["predicted"]
    )

    print("\nOverall correctness:")
    print(part["correct"].value_counts())

    print("\nActual vs predicted:")
    print(
        pd.crosstab(
            part["actual"],
            part["predicted"],
            rownames=["Actual"],
            colnames=["Predicted"]
        )
    )

    early = part[part["actual"] == "Early"].copy()

    print("\nEARLY PARTICIPANTS")
    print("Total:", len(early))
    print("Correct:", int(early["correct"].sum()))
    print("Incorrect:", int((~early["correct"]).sum()))

    print("\nEarly prediction distribution:")
    print(early["predicted"].value_counts())

    print("\nEarly participant details:")

    columns = [
        c for c in [
            "group_id",
            "actual",
            "predicted",
            "correct",
            "confidence"
        ]
        if c in early.columns
    ]

    print(
        early[columns].to_string(index=False)
    )

    print("\nIncorrect participants:")
    print(
        early[~early["correct"]][columns].to_string(
            index=False
        )
    )

print("\n" + "=" * 70)
print("ERROR INSPECTION COMPLETED")
print("=" * 70)
