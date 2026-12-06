
import os
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = r"datasets\processed\sensor_train.csv"
OUTPUT_DIR = "results/sensor_correlation_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading sensor training data...")

df = pd.read_csv(INPUT_FILE)

excluded = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [
    c for c in df.columns if c not in excluded
]

# Aggregate augmented sequences by participant and activity.
grouped = (
    df.groupby(["Name", "activity"])[features]
    .mean()
    .reset_index()
)

print("Participant/activity records:", len(grouped))
print("Features:", len(features))

# Overall feature correlation.
overall_corr = grouped[features].corr(method="pearson")

overall_corr.to_csv(
    f"{OUTPUT_DIR}/overall_correlation.csv"
)

# Identify highly correlated feature pairs.
pairs = []

for i in range(len(features)):
    for j in range(i + 1, len(features)):

        correlation = overall_corr.iloc[i, j]

        if abs(correlation) >= 0.90:
            pairs.append({
                "feature_1": features[i],
                "feature_2": features[j],
                "correlation": correlation
            })

pairs_df = pd.DataFrame(pairs)

if not pairs_df.empty:
    pairs_df = pairs_df.sort_values(
        "correlation",
        key=lambda x: x.abs(),
        ascending=False
    )

pairs_df.to_csv(
    f"{OUTPUT_DIR}/high_correlation_pairs.csv",
    index=False
)

print("\n========== HIGH CORRELATION PAIRS ==========")
print("Pairs with absolute correlation >= 0.90:", len(pairs_df))

if len(pairs_df):
    print(pairs_df.head(30).to_string(index=False))
else:
    print("No highly correlated pairs found.")

# Correlation heatmap.
plt.figure(figsize=(18, 15))

plt.imshow(
    overall_corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

plt.colorbar(label="Pearson correlation")

plt.xticks(
    range(len(features)),
    features,
    rotation=90,
    fontsize=5
)

plt.yticks(
    range(len(features)),
    features,
    fontsize=5
)

plt.title("Sensor Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/overall_correlation_heatmap.png",
    dpi=250
)

plt.close()

# Activity-wise correlations.
for activity in sorted(grouped["activity"].unique()):

    subset = grouped[grouped["activity"] == activity]

    corr = subset[features].corr()

    safe_name = activity.lower().replace("_data", "")

    corr.to_csv(
        f"{OUTPUT_DIR}/{safe_name}_correlation.csv"
    )

    print(
        f"\n{activity}: "
        f"Correlation matrix saved."
    )

print("\nSaved files in:", OUTPUT_DIR)
print("\nCORRELATION ANALYSIS COMPLETED")
