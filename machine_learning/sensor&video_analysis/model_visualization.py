
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. FOLDER CONFIGURATION
# ==========================================

INPUT_DIR = "results/model_training"
OUTPUT_DIR = "results/model_visualization"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD MODEL RESULTS
# ==========================================

cv_file = os.path.join(
    INPUT_DIR, "cross_validation_results.csv"
)

report_file = os.path.join(
    INPUT_DIR, "classification_report.csv"
)

metrics_file = os.path.join(
    INPUT_DIR, "final_metrics.csv"
)

predictions_file = os.path.join(
    INPUT_DIR, "test_predictions.csv"
)

cv = pd.read_csv(cv_file)
report = pd.read_csv(report_file)
metrics = pd.read_csv(metrics_file)
predictions = pd.read_csv(predictions_file)

print("\n========== MODEL VISUALIZATION ==========")


# ==========================================
# 3. MODEL COMPARISON GRAPH
# ==========================================

cv = cv.sort_values(
    by="Mean_CV_Macro_F1",
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=cv,
    x="Mean_CV_Macro_F1",
    y="Model"
)

plt.title("Model Comparison - Cross Validation")
plt.xlabel("Mean Macro F1 Score")
plt.ylabel("Machine Learning Models")
plt.xlim(0, 1)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "model_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================
# 4. CROSS VALIDATION VARIABILITY
# ==========================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=cv,
    x="Model",
    y="Mean_CV_Macro_F1"
)

plt.errorbar(
    x=range(len(cv)),
    y=cv["Mean_CV_Macro_F1"],
    yerr=cv["Std_CV_Macro_F1"],
    fmt="none",
    capsize=5
)

plt.title("Cross Validation Macro F1 with Standard Deviation")
plt.xlabel("Model")
plt.ylabel("Macro F1 Score")
plt.xticks(rotation=30, ha="right")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "cross_validation_variability.png"),
    dpi=300
)

plt.close()


# ==========================================
# 5. CLASSIFICATION REPORT GRAPH
# ==========================================

# Keep only the four severity classes.
class_report = report[
    report.iloc[:, 0].astype(str).isin(
        ["Healthy", "Early", "Moderate", "Severe"]
    )
].copy()

if not class_report.empty:

    class_report = class_report.set_index(
        class_report.columns[0]
    )

    score_columns = [
        col for col in
        ["precision", "recall", "f1-score"]
        if col in class_report.columns
    ]

    class_report[score_columns].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Class-wise Classification Performance")
    plt.xlabel("Severity Class")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(title="Metric")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "class_performance.png"),
        dpi=300
    )

    plt.close()


# ==========================================
# 6. FINAL MODEL METRICS GRAPH
# ==========================================

metric_data = metrics.iloc[0]

metric_names = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

# Support alternative column capitalization.
available_metrics = []

for name, column in zip(metric_names, metric_columns):
    if column in metrics.columns:
        available_metrics.append(
            (name, metric_data[column])
        )

if available_metrics:

    names = [item[0] for item in available_metrics]
    values = [item[1] for item in available_metrics]

    plt.figure(figsize=(8, 5))

    sns.barplot(x=names, y=values)

    plt.title("Final Model Performance")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "final_model_performance.png"),
        dpi=300
    )

    plt.close()


# ==========================================
# 7. PREDICTION DISTRIBUTION
# ==========================================

if (
    "actual_severity" in predictions.columns
    and "predicted_severity" in predictions.columns
):

    comparison = pd.crosstab(
        predictions["actual_severity"],
        predictions["predicted_severity"]
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        comparison,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Actual vs Predicted Severity")
    plt.xlabel("Predicted Severity")
    plt.ylabel("Actual Severity")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"),
        dpi=300
    )

    plt.close()


# ==========================================
# 8. SUMMARY
# ==========================================

print("\nVisualization completed!")

print("\nGenerated files:")

for file in os.listdir(OUTPUT_DIR):
    print(" -", file)

print("\nOutput folder:", OUTPUT_DIR)

print("\n==========================================")
