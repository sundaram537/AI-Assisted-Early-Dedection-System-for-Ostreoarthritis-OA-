
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = (
    "datasets/processed/consistent_sensor/"
    "sensor_features_consistent.csv"
)

OUTPUT_DIR = "results/selected_feature_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

selected = [
    "Data_5_difference_mean_absolute",
    "Data_6_rms",
    "Data_6_std",
    "Data_5_difference_rms",
    "Data_5_difference_std",
    "Data_6_difference_std",
    "Data_5_mean_absolute",
    "Data_5_rms",
    "Data_6_difference_rms",
    "Data_12_difference_mean_absolute",
    "Data_5_min",
    "Data_12_mean_absolute",
    "Data_5_std",
    "Data_12_difference_std",
    "Data_12_difference_rms",
    "Data_12_rms",
    "Data_12_max",
    "Data_12_std",
    "Data_10_mean_absolute",
    "Data_3_max"
]

selected = list(dict.fromkeys(selected))

print("Records:", len(df))
print("Participants:", df["Name"].nunique())
print("Selected features:", len(selected))

# Descriptive statistics by activity and label.
for activity in df["activity"].unique():

    subset = df[df["activity"] == activity]

    print("\n================================")
    print("ACTIVITY:", activity)
    print("================================")

    summary = subset.groupby("health_label")[
        selected
    ].agg(["mean", "std", "median"])

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            activity + "_feature_statistics.csv"
        )
    )

    print(summary.round(3).to_string())

# Plot feature distributions separately by activity.
for activity in df["activity"].unique():

    subset = df[df["activity"] == activity]

    for feature in selected:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=subset,
            x="health_label",
            y=feature,
            order=["Healthy", "Moderate", "Bad"]
        )

        plt.title(
            f"{feature} - {activity}"
        )

        plt.xlabel("Health label")
        plt.ylabel(feature)

        plt.tight_layout()

        filename = (
            activity.replace("_", "")
            + "_"
            + feature
            + ".png"
        )

        plt.savefig(
            os.path.join(OUTPUT_DIR, filename),
            dpi=150
        )

        plt.close()

print("\nFeature analysis completed.")
print("Results saved in:", OUTPUT_DIR)
