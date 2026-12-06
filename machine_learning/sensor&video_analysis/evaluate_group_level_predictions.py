
import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

INPUT_FILE = (
    "results/video_gait_10_index_pilot_independent/"
    "model_evaluation/oof_predictions.csv"
)

OUTPUT_DIR = (
    "results/video_gait_10_index_pilot_independent/"
    "model_evaluation"
)

df = pd.read_csv(INPUT_FILE)

classes = ["Early", "Healthy", "Moderate", "Severe"]

all_group_results = []

for (dataset, model), part in df.groupby(
    ["dataset", "model"]
):

    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("MODEL:", model)
    print("=" * 65)

    rows = []

    for group_id, group in part.groupby("group_id"):

        actual_classes = group["actual"].unique()
        predicted_classes = group["predicted"].unique()

        if len(actual_classes) != 1:
            raise ValueError(
                "Inconsistent actual labels for group "
                + str(group_id)
            )

        actual = actual_classes[0]

        # If both directions agree, retain that prediction.
        # If they disagree, mark the group unresolved.
        if len(predicted_classes) == 1:
            predicted = predicted_classes[0]
            status = "Agreement"
        else:
            predicted = None
            status = "Disagreement"

        rows.append({
            "dataset": dataset,
            "model": model,
            "group_id": group_id,
            "actual": actual,
            "predicted": predicted,
            "number_of_videos": len(group),
            "status": status
        })

    result = pd.DataFrame(rows)

    total_groups = len(result)
    resolved = result[result["status"] == "Agreement"].copy()
    disagreements = result[result["status"] == "Disagreement"]

    coverage = (
        len(resolved) / total_groups
        if total_groups else 0
    )

    print("Total recording groups:", total_groups)
    print("Groups with agreeing predictions:", len(resolved))
    print("Groups with disagreeing predictions:", len(disagreements))
    print("Prediction agreement coverage:", round(coverage, 4))

    print("\nNumber of videos per recording group:")
    print(result["number_of_videos"].value_counts().sort_index())

    if len(resolved) > 0:

        y_true = resolved["actual"]
        y_pred = resolved["predicted"]

        print("\nMetrics on groups with agreeing predictions:")
        print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
        print(
            "Balanced accuracy:",
            round(balanced_accuracy_score(y_true, y_pred), 4)
        )
        print(
            "Macro F1:",
            round(f1_score(
                y_true,
                y_pred,
                labels=classes,
                average="macro",
                zero_division=0
            ), 4)
        )

        print("\nGroup-level classification report:")
        print(classification_report(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0
        ))

    else:
        print("No groups had agreeing predictions.")

    print("\nGroup-level class counts:")
    print(result["actual"].value_counts().sort_index())

    all_group_results.append(result)

final_df = pd.concat(
    all_group_results,
    ignore_index=True
)

output_file = os.path.join(
    OUTPUT_DIR,
    "group_level_predictions.csv"
)

final_df.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("Group-level evaluation completed.")
