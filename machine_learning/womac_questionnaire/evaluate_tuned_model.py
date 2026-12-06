
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "reports" / "test_predictions.csv"

df = pd.read_csv(CSV_PATH)

actual = df["target_womac_total"]
predicted = df["predicted_womac_total"]

error = np.abs(actual - predicted)

print("\n===== PREDICTION TOLERANCE =====")
print(f"MAE: {mean_absolute_error(actual, predicted):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.4f}")
print(f"R2: {r2_score(actual, predicted):.4f}")

for limit in [5, 10, 15]:
    percentage = (error <= limit).mean() * 100
    print(f"Within ±{limit} points: {percentage:.2f}%")

print(f"\nTotal test predictions: {len(df)}")
