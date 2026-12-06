from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "womac_next_visit_xgboost.joblib"


def predict_next_visit(age_years, sex, knee_side, pain, stiffness, physical_function):
    """Forecast next recorded-visit WOMAC total. Arrays must contain 5, 2 and 17 values."""
    if len(pain) != 5 or len(stiffness) != 2 or len(physical_function) != 17:
        raise ValueError("Expected 5 pain, 2 stiffness and 17 physical-function responses.")
    values = list(pain) + list(stiffness) + list(physical_function)
    if any(v is not None and not 0 <= float(v) <= 4 for v in values):
        raise ValueError("OAI training response values must be between 0 and 4.")
    row = {"age_years": age_years, "sex": sex, "knee_side": knee_side.lower()}
    row.update({f"pain_{i+1}": pain[i] for i in range(5)})
    row.update({f"stiffness_{i+1}": stiffness[i] for i in range(2)})
    row.update({f"function_{i+1}": physical_function[i] for i in range(17)})
    artifact = joblib.load(MODEL_PATH)
    X = pd.DataFrame([row], columns=artifact["features"])
    return float(max(0, min(96, artifact["pipeline"].predict(X)[0])))

if __name__ == "__main__":
    # Example only; replace with actual patient responses.
    example = predict_next_visit(60, "F", "right", [1, 2, 1, 1, 2], [1, 2], [1] * 17)
    print(f"Predicted next-visit WOMAC total: {example:.1f}/96")
