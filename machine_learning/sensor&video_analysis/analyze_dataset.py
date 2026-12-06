
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "outputs/pose_quality_report.csv"

df = pd.read_csv(file_path)

os.makedirs("results", exist_ok=True)

print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

# ==========================================
# 2. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# ==========================================
# 3. DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate rows:", df.duplicated().sum())

# ==========================================
# 4. STATISTICAL ANALYSIS
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe(include="all").to_string())

# ==========================================
# 5. CLASS DISTRIBUTION
# ==========================================

print("\n========== SEVERITY DISTRIBUTION ==========")

print(df["severity"].value_counts())

print("\nCategory distribution:")
print(df["category"].value_counts())

# Save class distribution
df["severity"].value_counts().to_csv(
    "results/severity_distribution.csv"
)

# ==========================================
# 6. DETECTION RATE ANALYSIS
# ==========================================

print("\n========== DETECTION RATE ==========")

print(
    df.groupby("severity")["detection_rate"]
    .agg(["count", "mean", "min", "max", "std"])
)

# ==========================================
# 7. JOINT VISIBILITY ANALYSIS
# ==========================================

visibility_columns = [
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility"
]

print("\n========== JOINT VISIBILITY ==========")

print(
    df.groupby("severity")[visibility_columns]
    .mean()
)

# ==========================================
# 8. VISUALIZATION
# ==========================================

sns.set_theme(style="whitegrid")

# Severity distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="severity",
    order=["Healthy", "Early", "Moderate", "Severe"]
)

plt.title("Distribution of KOA Severity")
plt.xlabel("Severity")
plt.ylabel("Number of Sequences")

plt.tight_layout()
plt.savefig("results/severity_distribution.png")
plt.show()

# Detection rate by severity
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="severity",
    y="detection_rate",
    order=["Healthy", "Early", "Moderate", "Severe"]
)

plt.title("Pose Detection Rate by Severity")
plt.tight_layout()
plt.savefig("results/detection_rate.png")
plt.show()

# Joint visibility heatmap
plt.figure(figsize=(10, 6))

visibility_data = df.groupby("severity")[
    visibility_columns
].mean()

sns.heatmap(
    visibility_data,
    annot=True,
    cmap="YlGnBu",
    fmt=".3f"
)

plt.title("Average Joint Visibility by Severity")
plt.tight_layout()
plt.savefig("results/joint_visibility.png")
plt.show()

# Correlation analysis
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("results/correlation_matrix.png")
plt.show()

# ==========================================
# 9. SAVE CLEANED DATASET
# ==========================================

df_clean = df.drop_duplicates().copy()

df_clean.to_csv(
    "results/pose_quality_cleaned.csv",
    index=False
)

print("\n===================================")
print("DATASET ANALYSIS COMPLETED")
print("Check the results folder.")
print("===================================")
