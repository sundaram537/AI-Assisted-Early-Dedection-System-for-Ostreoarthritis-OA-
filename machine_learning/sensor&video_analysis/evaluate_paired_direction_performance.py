
import os
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

INPUT = (
    "results/video_gait_full_inventory/"
    "model_evaluation/direction_analysis/"
    "paired_direction_predictions.csv"
)

OUTPUT = (
    "results/video_gait_full_inventory/"
    "model_evaluation/direction_analysis/"
    "paired_subset_metrics.csv"
)

CLASSES = ["Early", "Healthy", "Moderate", "Severe"]

df = pd.read_csv(INPUT)

results = []

print("=" * 70)
print("PAIRED-SUBSET DIRECTION EVALUATION")
print("=" * 70)

for dataset in df["dataset"].unique():

    part = df[df["dataset"] == dataset].copy()

    print("\n" + "=" * 60)
    print("DATASET:", dataset)
    print("Paired groups:", len(part))
    print("=" * 60)

    for direction, prediction_column in [
        (
            "Left_to_Right",
            "left_to_right_prediction"
        ),
        (
            "Right_to_Left",
            "right_to_left_prediction"
        )
    ]:

        actual = part["actual_class"]
        predicted = part[prediction_column]

        accuracy = accuracy_score(actual, predicted)

        balanced = balanced_accuracy_score(
            actual, predicted
        )

        macro_f1 = f1_score(
            actual,
            predicted,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        print("\nDirection:", direction)
        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced, 4))
        print("Macro F1:", round(macro_f1, 4))

        print("\nClassification report:")
        print(
            classification_report(
                actual,
                predicted,
                labels=CLASSES,
                zero_division=0
            )
        )

        print("Confusion matrix:")
        print(
            confusion_matrix(
                actual,
                predicted,
                labels=CLASSES
            )
        )

        results.append({
            "dataset": dataset,
            "direction": direction,
            "paired_groups": len(part),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "macro_f1": macro_f1
        })

    print("\nPrediction transition table:")
    print(
        pd.crosstab(
            part["left_to_right_prediction"],
            part["right_to_left_prediction"],
            rownames=["LTR prediction"],
            colnames=["RTL prediction"]
        )
    )

summary = pd.DataFrame(results)

summary.to_csv(OUTPUT, index=False)

print("\n" + "=" * 70)
print("PAIRED-SUBSET EVALUATION COMPLETED")
print("=" * 70)
print(summary.to_string(index=False))
print("\nSaved:", OUTPUT)
