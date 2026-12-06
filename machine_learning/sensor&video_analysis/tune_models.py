
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAIN_PATH = "results/data_preparation/train_dataset.csv"
TEST_PATH = "results/data_preparation/test_dataset.csv"

OUTPUT_DIR = "results/hyperparameter_tuning"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "detection_rate",
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",
    "hip_visibility_difference",
    "knee_visibility_difference",
    "ankle_visibility_difference"
]

TARGET = "severity"
GROUP = "participant_group"

# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== HYPERPARAMETER TUNING ==========")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

required_columns = FEATURES + [TARGET, GROUP]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(
            f"Missing column in training data: {column}"
        )

    if column not in test_df.columns:
        raise ValueError(
            f"Missing column in testing data: {column}"
        )

X_train = train_df[FEATURES]
y_train = train_df[TARGET]
groups_train = train_df[GROUP]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Training participant groups:", groups_train.nunique())

# ==========================================
# 3. GROUP-AWARE CROSS VALIDATION
# ==========================================

cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

# ==========================================
# 4. DEFINE MODELS AND PARAMETERS
# ==========================================

models = {

    "Logistic Regression": {

        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000,
                random_state=42
            ))
        ]),

        "parameters": [
            {
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__class_weight": [None, "balanced"],
                "clf__solver": ["lbfgs"]
            }
        ]
    },

    "SVM": {

        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                random_state=42
            ))
        ]),

        "parameters": [

            {
                "clf__kernel": ["linear"],
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__class_weight": [None, "balanced"]
            },

            {
                "clf__kernel": ["rbf"],
                "clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", "auto"],
                "clf__class_weight": [None, "balanced"]
            }
        ]
    }
}

# ==========================================
# 5. HYPERPARAMETER SEARCH
# ==========================================

results = []
best_estimators = {}

for model_name, config in models.items():

    print("\n------------------------------------")
    print("Tuning:", model_name)
    print("------------------------------------")

    search = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["parameters"],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_estimators[model_name] = search.best_estimator_

    results.append({
        "Model": model_name,
        "Best_CV_Macro_F1": search.best_score_,
        "Best_Parameters": str(search.best_params_)
    })

    print("Best CV Macro F1:", round(search.best_score_, 4))
    print("Best parameters:", search.best_params_)

# ==========================================
# 6. COMPARE TUNED MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Best_CV_Macro_F1",
    ascending=False
)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuned_model_comparison.csv"
    ),
    index=False
)

print("\n========== TUNED MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]

best_model = best_estimators[best_model_name]

print("\nSelected tuned model:", best_model_name)

# ==========================================
# 7. SAVE TUNED MODEL
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "best_tuned_model.pkl"
)

joblib.dump(best_model, model_path)

print("\nTuned model saved:", model_path)

# ==========================================
# 8. FINAL TEST EVALUATION
# ==========================================

print("\n========== TEST EVALUATION ==========")

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("Selected model:", best_model_name)
print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1:", round(macro_f1, 4))

# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuned_classification_report.csv"
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

class_labels = ["Healthy", "Early", "Moderate", "Severe"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Tuned Model Confusion Matrix")
plt.xlabel("Predicted Severity")
plt.ylabel("Actual Severity")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "tuned_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 11. SAVE FINAL METRICS
# ==========================================

metrics_df = pd.DataFrame([{
    "model": best_model_name,
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": macro_f1
}])

metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuned_final_metrics.csv"
    ),
    index=False
)

# ==========================================
# 12. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "actual_severity": y_test.values,
    "predicted_severity": y_pred
})

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuned_test_predictions.csv"
    ),
    index=False
)

# ==========================================
# 13. COMPLETION
# ==========================================

print("\n========== TUNING COMPLETED ==========")

print("Best model:", best_model_name)
print("Final Test Macro F1:", round(macro_f1, 4))

print("\nCheck these folders:")
print(OUTPUT_DIR)
print(MODEL_DIR)
