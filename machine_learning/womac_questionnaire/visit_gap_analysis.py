
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports" / "baseline_comparison_predictions.csv"
)

CLEANED_FILE = (
    ROOT / "data" / "processed" / "cleaned_womac_long.csv"
)

REPORT_DIR = ROOT / "reports"

print("Loading prediction and original visit data...")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not CLEANED_FILE.exists():
    raise FileNotFoundError(CLEANED_FILE)

pred = pd.read_csv(PREDICTIONS_FILE)
clean = pd.read_csv(CLEANED_FILE)

# ==================================================
# 2. CHECK REQUIRED COLUMNS
# ==================================================

required_prediction_columns = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit",
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score"
]

missing = [
    col for col in required_prediction_columns
    if col not in pred.columns
]

if missing:
    raise ValueError(
        f"Missing prediction columns: {missing}"
    )

visit_col = next(
    (
        col for col in ["visit", "visit_id", "visit_name"]
        if col in clean.columns
    ),
    None
)

date_col = next(
    (
        col for col in [
            "interview_date",
            "visit_date",
            "date"
        ]
        if col in clean.columns
    ),
    None
)

if visit_col is None:
    raise ValueError(
        "Visit column not found in cleaned dataset.\n"
        f"Available columns: {clean.columns.tolist()}"
    )

if date_col is None:
    print(
        "WARNING: Assessment date column not found. "
        "Calendar-day analysis will be skipped."
    )
else:
    print("Assessment date column:", date_col)

# ==================================================
# 3. CONVERT NUMERIC COLUMNS
# ==================================================

numeric_columns = [
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score",
    "previous_tuned_prediction"
]

for col in numeric_columns:
    if col in pred.columns:
        pred[col] = pd.to_numeric(
            pred[col],
            errors="coerce"
        )

# Keep records with actual target and XGBoost prediction.
pred = pred.dropna(
    subset=[
        "actual_womac",
        "improved_predicted_womac"
    ]
).copy()

print("Prediction records:", len(pred))
print(
    "Prediction participants:",
    pred["subjectkey"].nunique()
)

# ==================================================
# 4. PREPARE CURRENT VISIT INFORMATION
# ==================================================

keys = ["subjectkey", "knee_side"]

current_columns = keys + [visit_col]

if date_col:
    current_columns.append(date_col)

current_data = clean[current_columns].copy()

current_data = current_data.rename(
    columns={
        visit_col: "current_visit"
    }
)

if date_col:
    current_data = current_data.rename(
        columns={
            date_col: "current_date"
        }
    )

    current_data["current_date"] = pd.to_datetime(
        current_data["current_date"],
        errors="coerce"
    )

# ==================================================
# 5. PREPARE TARGET VISIT INFORMATION
# ==================================================

target_data = clean[current_columns].copy()

target_data = target_data.rename(
    columns={
        visit_col: "target_next_visit"
    }
)

if date_col:
    target_data = target_data.rename(
        columns={
            date_col: "target_date"
        }
    )

    target_data["target_date"] = pd.to_datetime(
        target_data["target_date"],
        errors="coerce"
    )

# ==================================================
# 6. STANDARDIZE VISIT LABELS
# ==================================================

for frame, col in [
    (pred, "current_visit"),
    (pred, "target_next_visit"),
    (current_data, "current_visit"),
    (target_data, "target_next_visit")
]:

    frame[col] = (
        frame[col]
        .astype(str)
        .str.strip()
    )

# Check duplicate visit records before merging.

if current_data.duplicated(
    keys + ["current_visit"]
).any():

    raise ValueError(
        "Duplicate current visit records found."
    )

if target_data.duplicated(
    keys + ["target_next_visit"]
).any():

    raise ValueError(
        "Duplicate target visit records found."
    )

# ==================================================
# 7. MERGE VISIT DATES
# ==================================================

df = pred.merge(
    current_data,
    on=keys + ["current_visit"],
    how="left",
    validate="many_to_one"
)

df = df.merge(
    target_data,
    on=keys + ["target_next_visit"],
    how="left",
    validate="many_to_one"
)

# ==================================================
# 8. CALCULATE VISIT-WAVE GAP
# ==================================================

df["current_visit_number"] = pd.to_numeric(
    df["current_visit"].str.extract(
        r"(\d+)"
    )[0],
    errors="coerce"
)

df["target_visit_number"] = pd.to_numeric(
    df["target_next_visit"].str.extract(
        r"(\d+)"
    )[0],
    errors="coerce"
)

df["visit_wave_gap"] = (
    df["target_visit_number"]
    - df["current_visit_number"]
)

invalid_wave = (
    df["visit_wave_gap"].notna()
    & (df["visit_wave_gap"] <= 0)
)

if invalid_wave.any():
    print(
        "WARNING: Invalid visit-wave gaps:",
        int(invalid_wave.sum())
    )

    df.loc[invalid_wave, "visit_wave_gap"] = np.nan

# ==================================================
# 9. CALCULATE ACTUAL DATE GAP
# ==================================================

if date_col:

    df["date_gap_days"] = (
        df["target_date"]
        - df["current_date"]
    ).dt.days

    invalid_dates = (
        df["date_gap_days"].notna()
        & (df["date_gap_days"] <= 0)
    )

    if invalid_dates.any():

        print(
            "WARNING: Invalid calendar date gaps:",
            int(invalid_dates.sum())
        )

        df.loc[
            invalid_dates,
            "date_gap_days"
        ] = np.nan

else:

    df["date_gap_days"] = np.nan

# ==================================================
# 10. CALCULATE MODEL ERRORS
# ==================================================

df["xgboost_error"] = (
    df["improved_predicted_womac"]
    - df["actual_womac"]
)

df["absolute_error"] = (
    df["xgboost_error"].abs()
)

df["baseline_error"] = (
    df["baseline_current_score"]
    - df["actual_womac"]
)

df["baseline_absolute_error"] = (
    df["baseline_error"].abs()
)

# ==================================================
# 11. CREATE VISIT GAP GROUPS
# ==================================================

df["wave_gap_group"] = pd.cut(
    df["visit_wave_gap"],
    bins=[0, 1, 2, 3, 5, 10],
    labels=[
        "1 wave",
        "2 waves",
        "3 waves",
        "4-5 waves",
        "6-10 waves"
    ]
)

# ==================================================
# 12. PERFORMANCE CALCULATION FUNCTION
# ==================================================

def calculate_group_metrics(data, group_column):

    results = []

    for group, part in data.groupby(
        group_column,
        observed=False
    ):

        part = part.dropna(
            subset=[
                "actual_womac",
                "improved_predicted_womac"
            ]
        )

        if len(part) == 0:
            continue

        actual = part[
            "actual_womac"
        ].to_numpy()

        predicted = part[
            "improved_predicted_womac"
        ].to_numpy()

        errors = predicted - actual

        results.append({

            "Gap_Group": str(group),

            "Records": len(part),

            "Participants": (
                part["subjectkey"].nunique()
            ),

            "MAE": mean_absolute_error(
                actual,
                predicted
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            ),

            "Mean_Error_Bias": errors.mean(),

            "Within_10_Points_Percent": (
                np.abs(errors) <= 10
            ).mean() * 100,

            "Underprediction_Percent": (
                errors < 0
            ).mean() * 100,

            "Overprediction_Percent": (
                errors > 0
            ).mean() * 100

        })

    return pd.DataFrame(results)

# ==================================================
# 13. PERFORMANCE BY VISIT-WAVE GAP
# ==================================================

wave_results = calculate_group_metrics(
    df.dropna(
        subset=["visit_wave_gap"]
    ),
    "wave_gap_group"
)

# ==================================================
# 14. PERFORMANCE BY ACTUAL DATE GAP
# ==================================================

if date_col:

    df["date_gap_group"] = pd.cut(
        df["date_gap_days"],
        bins=[
            0,
            180,
            365,
            730,
            1460,
            np.inf
        ],
        labels=[
            "Up to 180 days",
            "181-365 days",
            "366-730 days",
            "731-1460 days",
            "Over 1460 days"
        ]
    )

    date_results = calculate_group_metrics(
        df.dropna(
            subset=["date_gap_days"]
        ),
        "date_gap_group"
    )

else:

    date_results = pd.DataFrame()

# ==================================================
# 15. FAIR BASELINE VS XGBOOST COMPARISON
# ==================================================

comparison_rows = []

for group, part in df.groupby(
    "wave_gap_group",
    observed=False
):

    # Important:
    # Both models must use exactly the same records.

    part = part.dropna(
        subset=[
            "actual_womac",
            "baseline_current_score",
            "improved_predicted_womac"
        ]
    )

    if len(part) == 0:
        continue

    actual = part[
        "actual_womac"
    ].to_numpy()

    baseline = part[
        "baseline_current_score"
    ].to_numpy()

    xgboost = part[
        "improved_predicted_womac"
    ].to_numpy()

    comparison_rows.append({

        "Visit_Gap": str(group),

        "Records": len(part),

        "Participants": (
            part["subjectkey"].nunique()
        ),

        "Baseline_MAE": mean_absolute_error(
            actual,
            baseline
        ),

        "XGBoost_MAE": mean_absolute_error(
            actual,
            xgboost
        ),

        "Baseline_RMSE": np.sqrt(
            mean_squared_error(
                actual,
                baseline
            )
        ),

        "XGBoost_RMSE": np.sqrt(
            mean_squared_error(
                actual,
                xgboost
            )
        )

    })

comparison = pd.DataFrame(
    comparison_rows
)

# ==================================================
# 16. SAVE REPORTS
# ==================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    REPORT_DIR / "visit_gap_detailed_predictions.csv",
    index=False
)

wave_results.to_csv(
    REPORT_DIR / "visit_gap_wave_analysis.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "visit_gap_model_comparison.csv",
    index=False
)

if not date_results.empty:

    date_results.to_csv(
        REPORT_DIR / "visit_gap_calendar_analysis.csv",
        index=False
    )

# ==================================================
# 17. DISPLAY RESULTS
# ==================================================

print("\n======================================")
print("VISIT GAP DATA AVAILABILITY")
print("======================================")

print("Total prediction records:", len(df))

print(
    "Records with valid wave gap:",
    int(df["visit_wave_gap"].notna().sum())
)

print(
    "Records with missing current dates:",
    int(df["current_date"].isna().sum())
    if date_col else "Date column unavailable"
)

print(
    "Records with missing target dates:",
    int(df["target_date"].isna().sum())
    if date_col else "Date column unavailable"
)

if date_col:

    print(
        "Records with valid date gap:",
        int(df["date_gap_days"].notna().sum())
    )

    print(
        "Median actual gap in days:",
        df["date_gap_days"].median()
    )

# ==================================================
# 18. PRINT WAVE GAP RESULTS
# ==================================================

print("\n======================================")
print("PERFORMANCE BY VISIT-WAVE GAP")
print("======================================")

if not wave_results.empty:
    print(
        wave_results.round(3).to_string(
            index=False
        )
    )
else:
    print("No valid visit-wave groups.")

# ==================================================
# 19. PRINT CALENDAR GAP RESULTS
# ==================================================

print("\n======================================")
print("PERFORMANCE BY ACTUAL DATE GAP")
print("======================================")

if not date_results.empty:

    print(
        date_results.round(3).to_string(
            index=False
        )
    )

else:

    print(
        "Calendar-day analysis unavailable "
        "because valid assessment dates were not found."
    )

# ==================================================
# 20. PRINT FAIR MODEL COMPARISON
# ==================================================

print("\n======================================")
print("BASELINE VS XGBOOST BY VISIT GAP")
print("======================================")

if not comparison.empty:

    print(
        comparison.round(3).to_string(
            index=False
        )
    )

else:

    print(
        "No common records available for comparison."
    )

# ==================================================
# 21. COMPLETION
# ==================================================

print("\n======================================")
print("SAVED REPORTS")
print("======================================")

print(
    REPORT_DIR / "visit_gap_detailed_predictions.csv"
)

print(
    REPORT_DIR / "visit_gap_wave_analysis.csv"
)

print(
    REPORT_DIR / "visit_gap_model_comparison.csv"
)

if not date_results.empty:

    print(
        REPORT_DIR / "visit_gap_calendar_analysis.csv"
    )

print("\nVisit-gap analysis completed successfully.")
