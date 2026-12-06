
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_PATH = "outputs/pose_quality_report.csv"
OUTPUT_DIR = "results/eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

SEVERITY_ORDER = [
    "Healthy",
    "Early",
    "Moderate",
    "Severe"
]

VISIBILITY_COLUMNS = [
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility"
]

# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)

# Convert severity into an ordered category
df["severity"] = pd.Categorical(
    df["severity"],
    categories=SEVERITY_ORDER,
    ordered=True
)

# =====================================================
# 3. SEVERITY DISTRIBUTION
# =====================================================

print("\n========== SEVERITY DISTRIBUTION ==========")

severity_counts = df["severity"].value_counts().reindex(
    SEVERITY_ORDER,
    fill_value=0
)

print(severity_counts)

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="severity",
    order=SEVERITY_ORDER
)

plt.title("Distribution of OA Severity Classes")
plt.xlabel("Severity")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/severity_distribution.png",
    dpi=300
)

plt.close()

# =====================================================
# 4. CATEGORY DISTRIBUTION
# =====================================================

print("\n========== CATEGORY DISTRIBUTION ==========")

category_counts = df["category"].value_counts()

print(category_counts)

plt.figure(figsize=(7, 5))

category_counts.plot(
    kind="bar",
    rot=0
)

plt.title("Distribution of Categories")
plt.xlabel("Category")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/category_distribution.png",
    dpi=300
)

plt.close()

# =====================================================
# 5. DETECTION RATE BY SEVERITY
# =====================================================

print("\n========== DETECTION RATE ANALYSIS ==========")

detection_summary = df.groupby(
    "severity",
    observed=False
)["detection_rate"].agg(
    ["mean", "median", "min", "max", "std"]
)

print(detection_summary)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="severity",
    y="detection_rate",
    order=SEVERITY_ORDER
)

plt.title("Pose Detection Rate by OA Severity")
plt.xlabel("Severity")
plt.ylabel("Detection Rate")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/detection_rate_by_severity.png",
    dpi=300
)

plt.close()

# =====================================================
# 6. JOINT VISIBILITY COMPARISON
# =====================================================

print("\n========== JOINT VISIBILITY ANALYSIS ==========")

visibility_summary = df.groupby(
    "severity",
    observed=False
)[VISIBILITY_COLUMNS].mean()

print(visibility_summary.round(3))

plt.figure(figsize=(12, 6))

visibility_summary.T.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Average Joint Visibility by Severity")
plt.xlabel("Joint")
plt.ylabel("Average Visibility")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Severity")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/joint_visibility_comparison.png",
    dpi=300
)

plt.close()

# =====================================================
# 7. JOINT VISIBILITY HEATMAP
# =====================================================

plt.figure(figsize=(11, 5))

sns.heatmap(
    visibility_summary,
    annot=True,
    cmap="YlGnBu",
    fmt=".3f"
)

plt.title("Average Joint Visibility Heatmap")
plt.xlabel("Joint")
plt.ylabel("Severity")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/joint_visibility_heatmap.png",
    dpi=300
)

plt.close()

# =====================================================
# 8. LEFT-RIGHT VISIBILITY COMPARISON
# =====================================================

print("\n========== LEFT-RIGHT VISIBILITY DIFFERENCE ==========")

df["hip_visibility_difference"] = abs(
    df["left_hip_visibility"] -
    df["right_hip_visibility"]
)

df["knee_visibility_difference"] = abs(
    df["left_knee_visibility"] -
    df["right_knee_visibility"]
)

df["ankle_visibility_difference"] = abs(
    df["left_ankle_visibility"] -
    df["right_ankle_visibility"]
)

difference_columns = [
    "hip_visibility_difference",
    "knee_visibility_difference",
    "ankle_visibility_difference"
]

difference_summary = df.groupby(
    "severity",
    observed=False
)[difference_columns].mean()

print(difference_summary.round(4))

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df.melt(
        id_vars="severity",
        value_vars=difference_columns,
        var_name="Joint",
        value_name="Visibility Difference"
    ),
    x="Joint",
    y="Visibility Difference",
    hue="severity"
)

plt.title("Left-Right Joint Visibility Differences")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/left_right_visibility_difference.png",
    dpi=300
)

plt.close()

# =====================================================
# 9. NUMERIC FEATURE CORRELATION
# =====================================================

print("\n========== FEATURE CORRELATION ==========")

numeric_columns = [
    "frames_detected",
    "detection_rate"
] + VISIBILITY_COLUMNS + difference_columns

correlation = df[numeric_columns].corr()

print(correlation.round(3))

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Between Numeric Features")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/feature_correlation.png",
    dpi=300
)

plt.close()

# =====================================================
# 10. CATEGORY VS SEVERITY
# =====================================================

print("\n========== CATEGORY VS SEVERITY ==========")

category_severity = pd.crosstab(
    df["category"],
    df["severity"]
)

print(category_severity)

category_severity.to_csv(
    f"{OUTPUT_DIR}/category_severity_distribution.csv"
)

# =====================================================
# 11. SAVE EDA SUMMARIES
# =====================================================

detection_summary.to_csv(
    f"{OUTPUT_DIR}/detection_rate_summary.csv"
)

visibility_summary.to_csv(
    f"{OUTPUT_DIR}/joint_visibility_summary.csv"
)

difference_summary.to_csv(
    f"{OUTPUT_DIR}/left_right_visibility_summary.csv"
)

correlation.to_csv(
    f"{OUTPUT_DIR}/feature_correlation.csv"
)

# =====================================================
# 12. COMPLETION
# =====================================================

print("\n======================================")
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("======================================")

print("\nAll graphs and summary files are saved in:")
print(OUTPUT_DIR)
