
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/best_model.pkl"
TRAIN_PATH = "results/data_preparation/train_dataset.csv"

OUTPUT_DIR = "results/shap_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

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

# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

print("\n========== SHAP ANALYSIS ==========")

model = joblib.load(MODEL_PATH)
train_df = pd.read_csv(TRAIN_PATH)

X_train = train_df[FEATURES]

print("Model loaded.")
print("Training data shape:", X_train.shape)

# ==========================================
# 3. EXTRACT SCALER AND CLASSIFIER
# ==========================================

if not hasattr(model, "named_steps"):
    raise ValueError("Expected a fitted sklearn Pipeline.")

scaler = None
classifier = None

for step in model.named_steps.values():

    if hasattr(step, "coef_"):
        classifier = step

    elif hasattr(step, "transform"):
        scaler = step

if scaler is None or classifier is None:
    raise ValueError(
        "Could not find scaler or Logistic Regression."
    )

X_scaled = scaler.transform(X_train)

print("Scaler and classifier extracted.")

# ==========================================
# 4. CREATE SHAP EXPLAINER
# ==========================================

print("\nCalculating SHAP values...")

explainer = shap.LinearExplainer(
    classifier,
    X_scaled
)

shap_values = explainer.shap_values(X_scaled)

print("SHAP calculation completed.")

# ==========================================
# 5. HANDLE MULTICLASS SHAP VALUES
# ==========================================

if isinstance(shap_values, list):

    # Older SHAP format:
    # One array per class
    class_values = [
        np.asarray(values)
        for values in shap_values
    ]

    values_3d = np.stack(
        class_values,
        axis=2
    )

else:

    values = np.asarray(shap_values)

    if values.ndim == 2:
        values_3d = values[:, :, np.newaxis]

    elif values.ndim == 3:
        values_3d = values

    else:
        raise ValueError(
            "Unexpected SHAP output dimensions: "
            + str(values.shape)
        )

classes = classifier.classes_

if values_3d.shape[2] != len(classes):
    raise ValueError(
        "SHAP output classes do not match model classes."
    )

# ==========================================
# 6. OVERALL FEATURE IMPORTANCE
# ==========================================

overall_importance = np.mean(
    np.abs(values_3d),
    axis=(0, 2)
)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Mean_Absolute_SHAP": overall_importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "overall_shap_importance.csv"
    ),
    index=False
)

# ==========================================
# 7. OVERALL SHAP BAR CHART
# ==========================================

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df,
    x="Mean_Absolute_SHAP",
    y="Feature"
)

plt.title("Overall SHAP Feature Importance")
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "overall_shap_importance.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 8. CLASS-WISE SHAP IMPORTANCE
# ==========================================

class_importance = np.mean(
    np.abs(values_3d),
    axis=0
).T

class_df = pd.DataFrame(
    class_importance,
    index=[str(c) for c in classes],
    columns=FEATURES
)

class_df.index.name = "Severity"

class_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "class_wise_shap_importance.csv"
    )
)

plt.figure(figsize=(13, 6))

sns.heatmap(
    class_df,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu"
)

plt.title("SHAP Feature Importance by Severity Class")
plt.xlabel("Features")
plt.ylabel("Severity Class")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "class_wise_shap_heatmap.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n========== SHAP FEATURE RANKING ==========")

print(
    importance_df.to_string(index=False)
)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print("-", filename)

print("\nSHAP analysis completed successfully.")

print("Output folder:", OUTPUT_DIR)
