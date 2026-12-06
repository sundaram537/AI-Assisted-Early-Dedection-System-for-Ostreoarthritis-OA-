
import os
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# =====================================================
# 1. CONFIGURATION
# =====================================================

TRAIN_PATH = "results/data_preparation/train_dataset.csv"
TEST_PATH = "results/data_preparation/test_dataset.csv"

OUTPUT_DIR = "results/model_training"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

SEVERITY_NAMES = [
    "Healthy",
    "Early",
    "Moderate",
    "Severe"
]

# Use original measurements and asymmetry features.
# Do not include redundant average features.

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

print("\n========== MACHINE LEARNING ==========")

# =====================================================
# 2. LOAD DATA
# =====================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df["severity_label"].astype(int)
y_test = test_df["severity_label"].astype(int)

groups_train = train_df["participant_group"]

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining class distribution:")
print(train_df["severity"].value_counts())

print("\nTesting class distribution:")
print(test_df["severity"].value_counts())

# =====================================================
# 3. DEFINE MACHINE LEARNING MODELS
# =====================================================

models = {

    "Decision Tree": Pipeline([
        ("scaler", StandardScaler()),
        ("model", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance"
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ])
}

# =====================================================
# 4. OPTIONAL XGBOOST
# =====================================================

try:
    from xgboost import XGBClassifier

    models["XGBoost"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=4,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\nXGBoost is available.")

except ImportError:
    print("\nXGBoost is not installed.")
    print("The other five models will be evaluated.")

# =====================================================
# 5. GROUP-AWARE CROSS VALIDATION
# =====================================================

print("\n========== CROSS VALIDATION ==========")

cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

cv_results = []

for name, model in models.items():

    print(f"\nEvaluating: {name}")

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    mean_score = scores.mean()
    std_score = scores.std()

    print("Fold scores:", scores.round(4))
    print("Mean macro F1:", round(mean_score, 4))
    print("Standard deviation:", round(std_score, 4))

    cv_results.append({
        "Model": name,
        "Mean_CV_Macro_F1": mean_score,
        "Std_CV_Macro_F1": std_score
    })

# =====================================================
# 6. SELECT BEST MODEL USING TRAINING CV
# =====================================================

cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values(
    by="Mean_CV_Macro_F1",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(cv_df.to_string(index=False))

cv_df.to_csv(
    f"{OUTPUT_DIR}/cross_validation_results.csv",
    index=False
)

best_model_name = cv_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nSelected model:", best_model_name)

# =====================================================
# 7. TRAIN SELECTED MODEL
# =====================================================

print("\n========== FINAL MODEL TRAINING ==========")

best_model.fit(X_train, y_train)

print("Model training completed.")

# =====================================================
# 8. FINAL TESTING
# =====================================================

print("\n========== TEST DATA EVALUATION ==========")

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

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\nSelected model:", best_model_name)
print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1-score:", round(f1, 4))

# =====================================================
# 9. CLASSIFICATION REPORT
# =====================================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=SEVERITY_NAMES,
    zero_division=0
)

print(report)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=SEVERITY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    f"{OUTPUT_DIR}/classification_report.csv"
)

# =====================================================
# 10. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3]
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=SEVERITY_NAMES,
    yticklabels=SEVERITY_NAMES
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Severity")
plt.ylabel("Actual Severity")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/confusion_matrix.png",
    dpi=300
)

plt.close()

# =====================================================
# 11. SAVE FINAL MODEL
# =====================================================

model_path = f"{MODEL_DIR}/best_model.pkl"

joblib.dump(best_model, model_path)

print("\nSaved model:", model_path)

# Save test predictions for analysis
prediction_df = test_df[
    ["participant_id", "participant_group", "severity"]
].copy()

prediction_df["actual_label"] = y_test.values
prediction_df["predicted_label"] = y_pred

prediction_df.to_csv(
    f"{OUTPUT_DIR}/test_predictions.csv",
    index=False
)

# =====================================================
# 12. SAVE FINAL METRICS
# =====================================================

metrics = pd.DataFrame([{
    "Best_Model": best_model_name,
    "Accuracy": accuracy,
    "Macro_Precision": precision,
    "Macro_Recall": recall,
    "Macro_F1": f1
}])

metrics.to_csv(
    f"{OUTPUT_DIR}/final_metrics.csv",
    index=False
)

print("\n======================================")
print("MODEL DEVELOPMENT COMPLETED")
print("======================================")

print("\nBest model:", best_model_name)
print("Final Macro F1:", round(f1, 4))

print("\nCheck these folders:")
print(OUTPUT_DIR)
print(MODEL_DIR)
