
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/best_model.pkl"
OUTPUT_DIR = "results/feature_importance"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

print("\n========== FEATURE IMPORTANCE ==========")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

# ==========================================
# 3. FIND LOGISTIC REGRESSION ESTIMATOR
# ==========================================

estimator = model

if hasattr(model, "named_steps"):
    for step in model.named_steps.values():
        if hasattr(step, "coef_"):
            estimator = step
            break

if not hasattr(estimator, "coef_"):
    raise ValueError(
        "Could not find Logistic Regression coefficients."
    )

coefficients = np.asarray(estimator.coef_)

# ==========================================
# 4. GET FEATURE NAMES
# ==========================================

if hasattr(model, "feature_names_in_"):
    feature_names = list(model.feature_names_in_)

else:
    raise ValueError(
        "Feature names are unavailable in the saved model. "
        "Please check how the model was trained."
    )

if coefficients.shape[-1] != len(feature_names):
    raise ValueError(
        "Number of coefficients does not match feature names."
    )

classes = [
    str(label)
    for label in estimator.classes_
]

print("\nFeatures:")
for feature in feature_names:
    print("-", feature)

# ==========================================
# 5. CREATE COEFFICIENT DATAFRAME
# ==========================================

coefficient_df = pd.DataFrame(
    coefficients,
    index=classes,
    columns=feature_names
)

coefficient_df.index.name = "Severity"

coefficient_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "class_coefficients.csv"
    )
)

# ==========================================
# 6. OVERALL FEATURE IMPORTANCE
# ==========================================

importance = np.mean(
    np.abs(coefficients),
    axis=0
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_Coefficient": importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_Coefficient",
    ascending=False
)

importance_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.csv"
    ),
    index=False
)

# ==========================================
# 7. FEATURE IMPORTANCE GRAPH
# ==========================================

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df,
    x="Mean_Absolute_Coefficient",
    y="Feature"
)

plt.title(
    "Overall Feature Importance - Logistic Regression"
)

plt.xlabel("Mean Absolute Standardized Coefficient")
plt.ylabel("Input Features")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "overall_feature_importance.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 8. CLASS-WISE COEFFICIENT HEATMAP
# ==========================================

plt.figure(figsize=(12, 6))

sns.heatmap(
    coefficient_df,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    center=0
)

plt.title(
    "Feature Coefficients for Each Severity Class"
)

plt.xlabel("Input Features")
plt.ylabel("Severity Class")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "class_coefficient_heatmap.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE RANKING ==========")

print(
    importance_df.to_string(index=False)
)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print("-", filename)

print("\nFeature importance analysis completed.")

print("Output folder:", OUTPUT_DIR)
