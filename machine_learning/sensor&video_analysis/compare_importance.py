
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = "results/importance_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

coefficient_file = (
    "results/feature_importance/feature_importance.csv"
)

shap_file = (
    "results/shap_analysis/overall_shap_importance.csv"
)

# ==========================================
# 2. LOAD RESULTS
# ==========================================

coefficient_df = pd.read_csv(coefficient_file)
shap_df = pd.read_csv(shap_file)

print("\n========== IMPORTANCE COMPARISON ==========")

# ==========================================
# 3. MERGE RESULTS
# ==========================================

comparison = pd.merge(
    coefficient_df,
    shap_df,
    on="Feature",
    how="inner"
)

if comparison.empty:
    raise ValueError("No matching features found.")

# ==========================================
# 4. CALCULATE RANKINGS
# ==========================================

comparison["Coefficient_Rank"] = (
    comparison["Mean_Absolute_Coefficient"]
    .rank(ascending=False, method="min")
)

comparison["SHAP_Rank"] = (
    comparison["Mean_Absolute_SHAP"]
    .rank(ascending=False, method="min")
)

comparison["Rank_Difference"] = (
    comparison["Coefficient_Rank"]
    - comparison["SHAP_Rank"]
)

comparison = comparison.sort_values(
    "SHAP_Rank"
)

comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "importance_comparison.csv"
    ),
    index=False
)

# ==========================================
# 5. SPEARMAN CORRELATION
# ==========================================

correlation, p_value = spearmanr(
    comparison["Coefficient_Rank"],
    comparison["SHAP_Rank"]
)

print("\nSpearman rank correlation:", round(correlation, 4))
print("P-value:", round(p_value, 4))

# ==========================================
# 6. RANK COMPARISON GRAPH
# ==========================================

rank_data = comparison[
    [
        "Feature",
        "Coefficient_Rank",
        "SHAP_Rank"
    ]
].melt(
    id_vars="Feature",
    var_name="Method",
    value_name="Rank"
)

plt.figure(figsize=(11, 7))

sns.barplot(
    data=rank_data,
    x="Rank",
    y="Feature",
    hue="Method"
)

plt.title("Feature Importance Ranking Comparison")
plt.xlabel("Feature Rank (1 = Highest Importance)")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "importance_rank_comparison.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== COMPARISON TABLE ==========")

print(
    comparison[
        [
            "Feature",
            "Coefficient_Rank",
            "SHAP_Rank",
            "Rank_Difference"
        ]
    ].to_string(index=False)
)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print("-", filename)

print("\nImportance comparison completed.")
