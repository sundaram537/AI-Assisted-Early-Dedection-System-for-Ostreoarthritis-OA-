
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

baseline_file = "results/model_training/test_predictions.csv"
tuned_file = "results/hyperparameter_tuning/tuned_test_predictions.csv"

output_dir = "results/baseline_tuned_comparison"
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

baseline_df = pd.read_csv(baseline_file)
tuned_df = pd.read_csv(tuned_file)

# --------------------------------------------------
# 3. CONVERT BASELINE NUMERIC LABELS
# --------------------------------------------------

label_mapping = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
}

baseline_df["actual_severity"] = (
    baseline_df["actual_label"].map(label_mapping)
)

baseline_df["predicted_severity"] = (
    baseline_df["predicted_label"].map(label_mapping)
)

# --------------------------------------------------
# 4. PREPARE PREDICTIONS
# --------------------------------------------------

baseline_actual = baseline_df["actual_severity"]
baseline_predicted = baseline_df["predicted_severity"]

tuned_actual = tuned_df["actual_severity"]
tuned_predicted = tuned_df["predicted_severity"]

# Verify that actual labels match row by row.
if len(baseline_df) != len(tuned_df):
    raise ValueError("Baseline and tuned files have different row counts.")

if not baseline_actual.reset_index(drop=True).equals(
    tuned_actual.reset_index(drop=True)
):
    raise ValueError(
        "Actual severity labels do not match row by row. "
        "Check the prediction ordering before comparing."
    )

# --------------------------------------------------
# 5. CALCULATE METRICS
# --------------------------------------------------

models = {
    "Baseline Logistic Regression": (
        baseline_actual,
        baseline_predicted
    ),
    "Tuned Logistic Regression": (
        tuned_actual,
        tuned_predicted
    )
}

results = []

for model_name, (actual, predicted) in models.items():

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(actual, predicted),
        "Macro Precision": precision_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            actual, predicted, average="macro", zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========\n")
print(results_df.round(4).to_string(index=False))

# Save metrics
results_df.to_csv(
    os.path.join(output_dir, "model_comparison.csv"),
    index=False
)

# --------------------------------------------------
# 6. CLASSIFICATION REPORTS
# --------------------------------------------------

class_names = ["Healthy", "Early", "Moderate", "Severe"]

for model_name, (actual, predicted) in models.items():

    report = classification_report(
        actual,
        predicted,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_classification_report.csv"
    )

    report_df.to_csv(
        os.path.join(output_dir, filename)
    )

# --------------------------------------------------
# 7. CONFUSION MATRICES
# --------------------------------------------------

for model_name, (actual, predicted) in models.items():

    cm = confusion_matrix(
        actual,
        predicted,
        labels=class_names
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    ax.set_title(model_name)
    plt.xticks(rotation=30)
    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        os.path.join(output_dir, filename),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 8. METRIC COMPARISON GRAPH
# --------------------------------------------------

metrics = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

plot_df = results_df.set_index("Model")[metrics]

ax = plot_df.T.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Baseline vs Tuned Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_xlabel("Evaluation Metrics")

plt.xticks(rotation=0)
plt.legend(title="Model")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "model_comparison.png"),
    dpi=300
)

plt.close()

print("\nComparison completed successfully.")
print("Results saved in:", output_dir)
