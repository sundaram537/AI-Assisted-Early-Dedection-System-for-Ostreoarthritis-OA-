from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "longitudinal_womac_pairs.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

NUMERIC = ["age_years"] + [f"pain_{i}" for i in range(1, 6)] + [f"stiffness_{i}" for i in range(1, 3)] + [f"function_{i}" for i in range(1, 18)]
CATEGORICAL = ["sex", "knee_side"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "target_womac_total"


def main():
    if not DATA.exists():
        raise FileNotFoundError("Run: python src/prepare_data.py first")
    df = pd.read_csv(DATA)
    df = df.dropna(subset=[TARGET, "subjectkey"]).copy()
    X = df[FEATURES].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.notna() & y.between(0, 96)
    X, y, groups = X.loc[valid], y.loc[valid], df.loc[valid, "subjectkey"]

    # Participant-level split prevents the same participant appearing in train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)])
    model = XGBRegressor(
        objective="reg:squarederror", n_estimators=450, max_depth=4,
        learning_rate=0.035, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=3.0, min_child_weight=5, random_state=42,
        n_jobs=-1, eval_metric="rmse"
    )
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)
    predictions = np.clip(pipeline.predict(X_test), 0, 96)

    metrics = {
        "task": "predict next recorded visit WOMAC total score from current visit demographics and 24 WOMAC answers",
        "n_training_rows": int(len(train_idx)),
        "n_test_rows": int(len(test_idx)),
        "unique_participants_total": int(groups.nunique()),
        "unique_participants_train": int(groups.iloc[train_idx].nunique()),
        "unique_participants_test": int(groups.iloc[test_idx].nunique()),
        "MAE_WOMAC_points": float(mean_absolute_error(y_test, predictions)),
        "RMSE_WOMAC_points": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
        "target_range": [0, 96],
        "features": FEATURES,
        "warning": "This is a retrospective next-visit score forecast, not a validated OA diagnosis or clinical risk classifier. Results require external validation before clinical use."
    }
    joblib.dump({"pipeline": pipeline, "features": FEATURES, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL, "target_range": [0, 96]}, MODEL_DIR / "womac_next_visit_xgboost.joblib")
    (REPORT_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))

    results = df.loc[valid, ["subjectkey", "current_visit", "target_next_visit", "knee_side", TARGET]].iloc[test_idx].copy()
    results["predicted_womac_total"] = predictions
    results.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {MODEL_DIR / 'womac_next_visit_xgboost.joblib'}")

if __name__ == "__main__":
    main()
