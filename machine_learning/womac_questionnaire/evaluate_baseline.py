
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = "data/processed/"
REPORTS = "reports/"

# Load data
clean = pd.read_csv(ROOT + "cleaned_womac_long.csv")
pairs = pd.read_csv(ROOT + "longitudinal_womac_pairs.csv")
pred = pd.read_csv(REPORTS + "improved_test_predictions.csv")

keys = ["subjectkey", "knee_side", "current_visit"]

# Get current complete WOMAC score
current = clean[
    ["subjectkey", "knee_side", "visit", "womac_total_current"]
].copy()

current = current.rename(columns={
    "visit": "current_visit",
    "womac_total_current": "current_womac_total"
})

# Merge current score into the longitudinal dataset
data = pairs.merge(
    current,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Merge predictions
data = data.merge(
    pred[keys + ["actual_womac", "improved_predicted_womac"]],
    on=keys,
    how="inner",
    validate="one_to_one"
)

# Keep records with complete current WOMAC scores
data = data.dropna(subset=[
    "current_womac_total",
    "actual_womac",
    "improved_predicted_womac"
])

actual = data["actual_womac"]
baseline = data["current_womac_total"]
model = data["improved_predicted_womac"]

def evaluate(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p)
    }

baseline_metrics = evaluate(actual, baseline)
model_metrics = evaluate(actual, model)

print("\n========== BASELINE VS XGBOOST ==========")
print("Common test records:", len(data))

print("\nCURRENT SCORE BASELINE:")
for k, v in baseline_metrics.items():
    print(f"{k}: {v:.4f}")

print("\nFEATURE-ENGINEERED XGBOOST:")
for k, v in model_metrics.items():
    print(f"{k}: {v:.4f}")

print("\n========== COMPARISON ==========")

if baseline_metrics["MAE"] < model_metrics["MAE"]:
    print("Baseline has lower MAE.")
else:
    print("XGBoost has lower MAE.")

print("\nMAE improvement by XGBoost:",
      round(baseline_metrics["MAE"] - model_metrics["MAE"], 4))

print("\nRecords excluded due to incomplete current scores:",
      len(pred) - len(data))

print("\n========== COMPLETED ==========")
