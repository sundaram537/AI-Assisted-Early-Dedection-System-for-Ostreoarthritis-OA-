
import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

BASE = "results/video_gait_full_inventory"
INPUT = os.path.join(
    BASE, "model_evaluation", "oof_predictions.csv"
)
OUTPUT = os.path.join(
    BASE, "model_evaluation", "direction_analysis"
)

os.makedirs(OUTPUT, exist_ok=True)

BEST_MODELS = {
    "left_knee": "SVM",
    "right_knee": "Logistic Regression",
    "bilateral": "SVM"
}

CLASSES = ["Early", "Healthy", "Moderate", "Severe"]

df = pd.read_csv(INPUT)

all_direction_results = []
all_pair_results = []

print("=" * 65)
print("FULL-INVENTORY DIRECTION EFFECT ANALYSIS")
print("=" * 65)

for dataset, best_model in BEST_MODELS.items():

    d = df[
        (df["dataset"] == dataset) &
        (df["model"] == best_model)
    ].copy()

    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("MODEL:", best_model)
    print("=" * 65)

    # --------------------------------------
    # PERFORMANCE BY WALKING DIRECTION
    # --------------------------------------

    for direction in ["Left_to_Right", "Right_to_Left"]:

        part = d[d["sequence"] == direction].copy()

        if len(part) == 0:
            continue

        acc = accuracy_score(
            part["actual"], part["predicted"]
        )

        bal_acc = balanced_accuracy_score(
            part["actual"], part["predicted"]
        )

        macro_f1 = f1_score(
            part["actual"],
            part["predicted"],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        print("\nDirection:", direction)
        print("Videos:", len(part))
        print("Groups:", part["group_id"].nunique())
        print("Accuracy:", round(acc, 4))
        print("Balanced accuracy:", round(bal_acc, 4))
        print("Macro F1:", round(macro_f1, 4))

        print("\nClass-wise report:")
        print(
            classification_report(
                part["actual"],
                part["predicted"],
                labels=CLASSES,
                zero_division=0
            )
        )

        all_direction_results.append({
            "dataset": dataset,
            "model": best_model,
            "direction": direction,
            "videos": len(part),
            "groups": part["group_id"].nunique(),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1
        })

    # --------------------------------------
    # PAIRED DIRECTION ANALYSIS
    # --------------------------------------

    print("\nPAIRED DIRECTION ANALYSIS")

    paired_records = []

    for group_id, group in d.groupby("group_id"):

        if group["sequence"].nunique() != 2:
            continue

        if len(group) != 2:
            continue

        ltr = group[
            group["sequence"] == "Left_to_Right"
        ]

        rtl = group[
            group["sequence"] == "Right_to_Left"
        ]

        if len(ltr) != 1 or len(rtl) != 1:
            continue

        ltr = ltr.iloc[0]
        rtl = rtl.iloc[0]

        agreement = (
            ltr["predicted"] == rtl["predicted"]
        )

        record = {
            "dataset": dataset,
            "group_id": group_id,
            "actual_class": ltr["actual"],
            "left_to_right_prediction": ltr["predicted"],
            "right_to_left_prediction": rtl["predicted"],
            "actual_labels_match": (
                ltr["actual"] == rtl["actual"]
            ),
            "predictions_agree": agreement,
            "left_to_right_correct": (
                ltr["actual"] == ltr["predicted"]
            ),
            "right_to_left_correct": (
                rtl["actual"] == rtl["predicted"]
            )
        }

        paired_records.append(record)
        all_pair_results.append(record)

    paired_df = pd.DataFrame(paired_records)

    if len(paired_df) == 0:
        print("No paired groups available.")
        continue

    print("Paired groups:", len(paired_df))
    print(
        "Matching actual labels:",
        int(paired_df["actual_labels_match"].sum())
    )

    agreements = int(
        paired_df["predictions_agree"].sum()
    )

    print("Prediction agreements:", agreements)
    print(
        "Prediction disagreement:",
        len(paired_df) - agreements
    )

    print(
        "Prediction agreement rate:",
        round(
            paired_df["predictions_agree"].mean(),
            4
        )
    )

    print(
        "LTR paired accuracy:",
        round(
            paired_df["left_to_right_correct"].mean(),
            4
        )
    )

    print(
        "RTL paired accuracy:",
        round(
            paired_df["right_to_left_correct"].mean(),
            4
        )
    )

# ------------------------------------------
# SAVE RESULTS
# ------------------------------------------

direction_df = pd.DataFrame(all_direction_results)
paired_df = pd.DataFrame(all_pair_results)

direction_df.to_csv(
    os.path.join(
        OUTPUT, "direction_performance.csv"
    ),
    index=False
)

paired_df.to_csv(
    os.path.join(
        OUTPUT, "paired_direction_predictions.csv"
    ),
    index=False
)

print("\n" + "=" * 65)
print("DIRECTION ANALYSIS COMPLETED")
print("=" * 65)

print("\nDirection performance summary:")
print(direction_df.to_string(index=False))

print("\nSaved files:")
print("direction_performance.csv")
print("paired_direction_predictions.csv")
print("\nOutput:", OUTPUT)
