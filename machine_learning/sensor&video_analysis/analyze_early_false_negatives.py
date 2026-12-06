
import os
import glob
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    recall_score
)

# =========================================================
# CONFIGURATION
# =========================================================

INPUT_DIR = (
    "results/video_gait_full_inventory/"
    "direction_averaging_evaluation"
)

OUTPUT_DIR = (
    "results/video_gait_full_inventory/"
    "early_false_negative_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = [
    "Early",
    "Healthy",
    "Moderate",
    "Severe"
]

# =========================================================
# LOAD ALL NINE EXPERIMENTS
# =========================================================

files = glob.glob(
    os.path.join(INPUT_DIR, "*_predictions.csv")
)

if not files:
    raise FileNotFoundError(
        "No prediction files found in: " + INPUT_DIR
    )

all_predictions = []

print("=" * 75)
print("EARLY-STAGE FALSE-NEGATIVE INVESTIGATION")
print("=" * 75)

print("Prediction files found:", len(files))

for file in sorted(files):

    df = pd.read_csv(file)

    required = {
        "group_id",
        "actual",
        "predicted",
        "dataset",
        "method"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {file}: {missing}"
        )

    df["source_file"] = os.path.basename(file)

    df["correct"] = (
        df["actual"].astype(str)
        == df["predicted"].astype(str)
    )

    all_predictions.append(df)

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions["experiment"] = (
    predictions["dataset"].astype(str)
    + "_"
    + predictions["method"].astype(str)
)

print("Total prediction rows:", len(predictions))
print(
    "Unique experiments:",
    predictions["experiment"].nunique()
)

# =========================================================
# ANALYZE EACH EXPERIMENT
# =========================================================

experiment_results = []
false_negative_records = []
early_participant_records = []

for experiment, data in predictions.groupby("experiment"):

    data = data.copy()

    print("\n" + "=" * 70)
    print("EXPERIMENT:", experiment)
    print("=" * 70)

    actual = data["actual"].astype(str)
    predicted = data["predicted"].astype(str)

    early_mask = actual == "Early"

    early_data = data[early_mask].copy()

    early_total = len(early_data)

    early_correct = int(
        (
            early_data["predicted"].astype(str)
            == "Early"
        ).sum()
    )

    early_missed = early_total - early_correct

    early_recall = (
        early_correct / early_total
        if early_total else 0
    )

    print("Total Early participants:", early_total)
    print("Correctly detected Early:", early_correct)
    print("Early false negatives:", early_missed)
    print("Early recall:", round(early_recall, 4))

    print("\nConfusion matrix:")
    cm = confusion_matrix(
        actual,
        predicted,
        labels=CLASSES
    )

    print(
        pd.DataFrame(
            cm,
            index=["Actual_" + c for c in CLASSES],
            columns=["Predicted_" + c for c in CLASSES]
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=CLASSES,
            zero_division=0
        )
    )

    # -----------------------------------------------------
    # EARLY FALSE NEGATIVES
    # -----------------------------------------------------

    missed = early_data[
        early_data["predicted"].astype(str) != "Early"
    ].copy()

    print("\nEarly false-negative destinations:")

    if len(missed):

        print(
            missed["predicted"]
            .value_counts()
            .to_string()
        )

    else:
        print("No Early false negatives.")

    for _, row in early_data.iterrows():

        is_missed = str(row["predicted"]) != "Early"

        early_participant_records.append({
            "experiment": experiment,
            "dataset": row["dataset"],
            "method": row["method"],
            "group_id": row["group_id"],
            "actual": row["actual"],
            "predicted": row["predicted"],
            "correct": not is_missed
        })

    for _, row in missed.iterrows():

        false_negative_records.append({
            "experiment": experiment,
            "dataset": row["dataset"],
            "method": row["method"],
            "group_id": row["group_id"],
            "actual": row["actual"],
            "predicted": row["predicted"]
        })

    experiment_results.append({
        "experiment": experiment,
        "dataset": data["dataset"].iloc[0],
        "method": data["method"].iloc[0],
        "participants": len(data),
        "early_total": early_total,
        "early_correct": early_correct,
        "early_false_negatives": early_missed,
        "early_recall": early_recall,
        "accuracy": (actual == predicted).mean()
    })

# =========================================================
# SAVE DETAILED RESULTS
# =========================================================

experiment_summary = pd.DataFrame(
    experiment_results
)

false_negatives = pd.DataFrame(
    false_negative_records
)

early_participants = pd.DataFrame(
    early_participant_records
)

experiment_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "experiment_early_recall_summary.csv"
    ),
    index=False
)

false_negatives.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "all_early_false_negatives.csv"
    ),
    index=False
)

early_participants.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "all_early_participant_predictions.csv"
    ),
    index=False
)

# =========================================================
# REPEATED EARLY FALSE NEGATIVES
# =========================================================

print("\n" + "=" * 75)
print("REPEATED EARLY FALSE-NEGATIVE ANALYSIS")
print("=" * 75)

if not early_participants.empty:

    participant_summary = (
        early_participants
        .groupby("group_id")
        .agg(
            experiments_present=("experiment", "nunique"),
            times_correct=("correct", "sum"),
            times_missed=(
                "correct",
                lambda x: int((~x).sum())
            )
        )
        .reset_index()
    )

    participant_summary["miss_rate"] = (
        participant_summary["times_missed"]
        / participant_summary["experiments_present"]
    )

    participant_summary = participant_summary.sort_values(
        ["times_missed", "miss_rate", "group_id"],
        ascending=[False, False, True]
    )

    print("\nParticipant-level Early detection consistency:")
    print(
        participant_summary.to_string(index=False)
    )

    participant_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "repeated_early_false_negative_summary.csv"
        ),
        index=False
    )

    print("\nParticipants missed in at least 2 experiments:")

    repeated = participant_summary[
        participant_summary["times_missed"] >= 2
    ]

    if len(repeated):
        print(repeated.to_string(index=False))
    else:
        print("None.")

# =========================================================
# FINAL COMPARISON
# =========================================================

print("\n" + "=" * 75)
print("EARLY RECALL COMPARISON ACROSS ALL EXPERIMENTS")
print("=" * 75)

print(
    experiment_summary[
        [
            "experiment",
            "participants",
            "early_total",
            "early_correct",
            "early_false_negatives",
            "early_recall"
        ]
    ].round(4).to_string(index=False)
)

print("\nTotal Early false-negative records:",
      len(false_negatives))

print("\nSaved analysis files in:")
print(OUTPUT_DIR)

print("\nEARLY FALSE-NEGATIVE ANALYSIS COMPLETED")
