
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports" / "baseline_comparison_predictions.csv"
)

CLEANED_FILE = (
    ROOT / "data" / "processed" / "cleaned_womac_long.csv"
)

REPORT_DIR = ROOT / "reports"

ERROR_THRESHOLD = 30

PAIN = [f"pain_{i}" for i in range(1, 6)]
STIFFNESS = [f"stiffness_{i}" for i in range(1, 3)]
FUNCTION = [f"function_{i}" for i in range(1, 18)]

ITEMS = PAIN + STIFFNESS + FUNCTION

KEYS = ["subjectkey", "knee_side"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, candidates, description):

    for column in candidates:
        if column in data.columns:
            return column

    raise ValueError(
        f"Could not identify {description}.\n"
        f"Available columns: {data.columns.tolist()}"
    )


def numeric_column(data, column):

    if column in data.columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )


def calculate_changed_items(current, following):

    """
    Compare two equally shaped NumPy arrays.

    Missing answers are excluded from comparisons.
    """

    comparable = (
        np.isfinite(current)
        & np.isfinite(following)
    )

    changes = np.abs(following - current)

    changed = (
        (following != current)
        & comparable
    )

    comparable_count = comparable.sum(axis=1)

    changed_count = changed.sum(axis=1)

    mean_change = np.divide(
        np.where(comparable, changes, 0).sum(axis=1),
        comparable_count,
        out=np.full(len(current), np.nan),
        where=comparable_count > 0
    )

    return comparable_count, changed_count, mean_change


def complete_domain_score(data, columns):

    """
    Calculate a domain score only if all domain
    questions have been answered.
    """

    return data[columns].sum(
        axis=1,
        min_count=len(columns)
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

print("Loading prediction and original questionnaire data...")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not CLEANED_FILE.exists():
    raise FileNotFoundError(CLEANED_FILE)

pred = pd.read_csv(PREDICTIONS_FILE)

clean = pd.read_csv(CLEANED_FILE)

print("Prediction records:", len(pred))


# ============================================================
# 4. IDENTIFY VISIT AND DATE COLUMNS
# ============================================================

visit_col = find_column(
    clean,
    ["visit", "visit_id", "visit_name"],
    "visit column"
)

date_col = next(
    (
        c for c in [
            "interview_date",
            "visit_date",
            "date"
        ]
        if c in clean.columns
    ),
    None
)

print("Visit column:", visit_col)
print("Date column:", date_col)


# ============================================================
# 5. VALIDATE REQUIRED COLUMNS
# ============================================================

required_prediction_columns = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit",
    "actual_womac",
    "improved_predicted_womac"
]

missing = [
    c for c in required_prediction_columns
    if c not in pred.columns
]

if missing:
    raise ValueError(
        f"Missing prediction columns: {missing}"
    )

required_clean_columns = (
    KEYS + [visit_col] + ITEMS
)

missing = [
    c for c in required_clean_columns
    if c not in clean.columns
]

if missing:
    raise ValueError(
        f"Missing questionnaire columns: {missing}"
    )


# ============================================================
# 6. PREPARE PREDICTIONS
# ============================================================

pred = pred.copy()

for column in [
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score"
]:

    numeric_column(pred, column)


pred = pred.dropna(
    subset=[
        "actual_womac",
        "improved_predicted_womac"
    ]
).copy()


for column in [
    "current_visit",
    "target_next_visit"
]:

    pred[column] = (
        pred[column]
        .astype(str)
        .str.strip()
    )


pred["prediction_error"] = (
    pred["improved_predicted_womac"]
    - pred["actual_womac"]
)

pred["absolute_error"] = (
    pred["prediction_error"].abs()
)


pred["prediction_direction"] = np.select(
    [
        pred["prediction_error"] < 0,
        pred["prediction_error"] > 0
    ],
    [
        "Underprediction",
        "Overprediction"
    ],
    default="Exact prediction"
)


current_wave = pd.to_numeric(
    pred["current_visit"].str.extract(
        r"(\d+)"
    )[0],
    errors="coerce"
)

next_wave = pd.to_numeric(
    pred["target_next_visit"].str.extract(
        r"(\d+)"
    )[0],
    errors="coerce"
)

pred["visit_gap"] = (
    next_wave - current_wave
)


print("Valid prediction records:", len(pred))
print(
    "Participants:",
    pred["subjectkey"].nunique()
)


# ============================================================
# 7. PREPARE ORIGINAL QUESTIONNAIRE DATA
# ============================================================

clean = clean.copy()

clean[visit_col] = (
    clean[visit_col]
    .astype(str)
    .str.strip()
)

for column in ITEMS:
    numeric_column(clean, column)


if date_col:

    clean[date_col] = pd.to_datetime(
        clean[date_col],
        errors="coerce"
    )


# Number of answered questions.
clean["answered_items_audit"] = (
    clean[ITEMS].notna().sum(axis=1)
)


# Complete WOMAC score only.
clean["calculated_womac"] = (
    clean[ITEMS].sum(
        axis=1,
        min_count=24
    )
)


# Domain scores.
clean["pain_score_audit"] = (
    complete_domain_score(clean, PAIN)
)

clean["stiffness_score_audit"] = (
    complete_domain_score(clean, STIFFNESS)
)

clean["function_score_audit"] = (
    complete_domain_score(clean, FUNCTION)
)


# ============================================================
# 8. CHECK DUPLICATE RECORDS
# ============================================================

duplicate_mask = clean.duplicated(
    ["subjectkey", "knee_side", visit_col],
    keep=False
)

duplicate_count = int(duplicate_mask.sum())

print("Duplicate questionnaire rows:", duplicate_count)

if duplicate_count > 0:

    raise ValueError(
        "Duplicate subject/knee/visit records found. "
        "Please inspect cleaned_womac_long.csv."
    )


# ============================================================
# 9. CREATE CURRENT VISIT DATA
# ============================================================

selected_columns = (
    KEYS
    + [visit_col]
    + ITEMS
    + [
        "answered_items_audit",
        "calculated_womac",
        "pain_score_audit",
        "stiffness_score_audit",
        "function_score_audit"
    ]
)

if date_col:
    selected_columns.append(date_col)


current_data = clean[
    selected_columns
].copy()


current_rename = {
    visit_col: "current_visit",
    "answered_items_audit": "current_answered_items",
    "calculated_womac": "current_calculated_womac",
    "pain_score_audit": "current_pain_score",
    "stiffness_score_audit": "current_stiffness_score",
    "function_score_audit": "current_function_score"
}


for column in ITEMS:
    current_rename[column] = f"current_{column}"


if date_col:
    current_rename[date_col] = "current_date"


current_data = current_data.rename(
    columns=current_rename
)


# ============================================================
# 10. CREATE NEXT VISIT DATA
# ============================================================

target_data = clean[
    selected_columns
].copy()


target_rename = {
    visit_col: "target_next_visit",
    "answered_items_audit": "next_answered_items",
    "calculated_womac": "next_calculated_womac",
    "pain_score_audit": "next_pain_score",
    "stiffness_score_audit": "next_stiffness_score",
    "function_score_audit": "next_function_score"
}


for column in ITEMS:
    target_rename[column] = f"next_{column}"


if date_col:
    target_rename[date_col] = "target_date"


target_data = target_data.rename(
    columns=target_rename
)


# ============================================================
# 11. MERGE CURRENT QUESTIONNAIRE
# ============================================================

print("Matching current visit questionnaire records...")

df = pred.merge(
    current_data,
    on=[
        "subjectkey",
        "knee_side",
        "current_visit"
    ],
    how="left",
    validate="many_to_one"
)


# ============================================================
# 12. MERGE NEXT VISIT QUESTIONNAIRE
# ============================================================

print("Matching next visit questionnaire records...")

df = df.merge(
    target_data,
    on=[
        "subjectkey",
        "knee_side",
        "target_next_visit"
    ],
    how="left",
    validate="many_to_one"
)


# ============================================================
# 13. VERIFY NEXT VISIT WOMAC SCORE
# ============================================================

df["target_score_difference"] = (
    df["actual_womac"]
    - df["next_calculated_womac"]
)


matched_target = (
    df["next_calculated_womac"].notna()
)

mismatch_count = int(
    (
        df.loc[
            matched_target,
            "target_score_difference"
        ].abs() > 0.001
    ).sum()
)


print(
    "Target score mismatches:",
    mismatch_count
)

if mismatch_count > 0:

    print(
        "WARNING: Some target scores do not match "
        "the original questionnaire totals."
    )


# ============================================================
# 14. CALCULATE DATE GAP
# ============================================================

if date_col:

    df["date_gap_days"] = (
        df["target_date"]
        - df["current_date"]
    ).dt.days

else:

    df["date_gap_days"] = np.nan


# ============================================================
# 15. CALCULATE DOMAIN AND ITEM CHANGES
# ============================================================

print("Calculating questionnaire changes...")

for name, columns in [
    ("pain", PAIN),
    ("stiffness", STIFFNESS),
    ("function", FUNCTION)
]:

    current_cols = [
        f"current_{c}" for c in columns
    ]

    next_cols = [
        f"next_{c}" for c in columns
    ]

    current_array = df[
        current_cols
    ].to_numpy(dtype=float)

    next_array = df[
        next_cols
    ].to_numpy(dtype=float)

    comparable, changed, mean_change = (
        calculate_changed_items(
            current_array,
            next_array
        )
    )

    df[f"{name}_comparable_items"] = comparable

    df[f"{name}_changed_items"] = changed

    df[f"{name}_mean_absolute_item_change"] = (
        mean_change
    )


# Overall 24-question comparison.

current_array = df[
    [f"current_{c}" for c in ITEMS]
].to_numpy(dtype=float)

next_array = df[
    [f"next_{c}" for c in ITEMS]
].to_numpy(dtype=float)


comparable, changed, mean_change = (
    calculate_changed_items(
        current_array,
        next_array
    )
)


df["comparable_items"] = comparable

df["changed_items"] = changed

df["mean_absolute_item_change"] = mean_change


# ============================================================
# 16. CALCULATE DOMAIN SCORE CHANGES
# ============================================================

df["pain_score_change"] = (
    df["next_pain_score"]
    - df["current_pain_score"]
)

df["stiffness_score_change"] = (
    df["next_stiffness_score"]
    - df["current_stiffness_score"]
)

df["function_score_change"] = (
    df["next_function_score"]
    - df["current_function_score"]
)


# ============================================================
# 17. IDENTIFY EXTREME PREDICTIONS
# ============================================================

extreme = df[
    df["absolute_error"] > ERROR_THRESHOLD
].copy()


normal = df[
    df["absolute_error"] <= ERROR_THRESHOLD
].copy()


print("\n========================================")
print("EXTREME CASE COUNTS")
print("========================================")

print("All records:", len(df))

print("Errors > 30:", len(extreme))

print("Errors <= 30:", len(normal))

print(
    "Extreme-case participants:",
    extreme["subjectkey"].nunique()
)

print(
    "Extreme underpredictions:",
    int(
        (extreme["prediction_error"] < 0).sum()
    )
)

print(
    "Extreme overpredictions:",
    int(
        (extreme["prediction_error"] > 0).sum()
    )
)


# ============================================================
# 18. BUILD GROUP SUMMARY
# ============================================================

summary_rows = []


for label, part in [
    ("Errors <= 30", normal),
    ("Errors > 30", extreme)
]:

    if len(part) == 0:
        continue

    summary_rows.append({

        "Group": label,

        "Records": len(part),

        "Participants": part["subjectkey"].nunique(),

        "Mean_Absolute_Error": (
            part["absolute_error"].mean()
        ),

        "Median_Absolute_Error": (
            part["absolute_error"].median()
        ),

        "Mean_Visit_Gap": (
            part["visit_gap"].mean()
        ),

        "Median_Date_Gap_Days": (
            part["date_gap_days"].median()
        ),

        "Mean_Current_Answered_Items": (
            part["current_answered_items"].mean()
        ),

        "Mean_Next_Answered_Items": (
            part["next_answered_items"].mean()
        ),

        "Mean_Changed_Items": (
            part["changed_items"].mean()
        ),

        "Mean_Item_Change": (
            part["mean_absolute_item_change"].mean()
        ),

        "Underprediction_Percent": (
            (part["prediction_error"] < 0).mean()
            * 100
        ),

        "Overprediction_Percent": (
            (part["prediction_error"] > 0).mean()
            * 100
        )

    })


summary = pd.DataFrame(summary_rows)


# ============================================================
# 19. CREATE DETAILED EXTREME CASE REPORT
# ============================================================

detail_columns = [

    "subjectkey",
    "knee_side",

    "current_visit",
    "target_next_visit",

    "visit_gap",
    "date_gap_days",

    "actual_womac",
    "improved_predicted_womac",

    "prediction_error",
    "absolute_error",
    "prediction_direction",

    "current_answered_items",
    "next_answered_items",

    "current_calculated_womac",
    "next_calculated_womac",

    "current_pain_score",
    "next_pain_score",
    "pain_score_change",

    "current_stiffness_score",
    "next_stiffness_score",
    "stiffness_score_change",

    "current_function_score",
    "next_function_score",
    "function_score_change",

    "comparable_items",
    "changed_items",
    "mean_absolute_item_change",

    "pain_changed_items",
    "stiffness_changed_items",
    "function_changed_items",

    "pain_mean_absolute_item_change",
    "stiffness_mean_absolute_item_change",
    "function_mean_absolute_item_change"
]


detail_columns = [
    c for c in detail_columns
    if c in extreme.columns
]


extreme_detail = extreme[
    detail_columns
].sort_values(
    "absolute_error",
    ascending=False
)


# ============================================================
# 20. CREATE ORIGINAL ANSWER COMPARISON REPORT
# ============================================================

item_columns = []

for column in ITEMS:

    item_columns.extend([
        f"current_{column}",
        f"next_{column}"
    ])


questionnaire_columns = [

    "subjectkey",
    "knee_side",

    "current_visit",
    "target_next_visit",

    "actual_womac",
    "improved_predicted_womac",

    "prediction_error",
    "absolute_error"

] + item_columns


questionnaire_detail = extreme[
    questionnaire_columns
].sort_values(
    "absolute_error",
    ascending=False
)


# ============================================================
# 21. SAVE CSV REPORTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


summary_path = (
    REPORT_DIR / "extreme_case_group_summary.csv"
)

detail_path = (
    REPORT_DIR / "extreme_case_detailed_audit.csv"
)

answers_path = (
    REPORT_DIR / "extreme_case_questionnaire_answers.csv"
)


summary.to_csv(
    summary_path,
    index=False
)

extreme_detail.to_csv(
    detail_path,
    index=False
)

questionnaire_detail.to_csv(
    answers_path,
    index=False
)


# ============================================================
# 22. DISPLAY SUMMARY
# ============================================================

print("\n========================================")
print("EXTREME CASE GROUP SUMMARY")
print("========================================")


if not summary.empty:

    print(
        summary.round(2).to_string(
            index=False
        )
    )

else:

    print("No records available.")


# ============================================================
# 23. DISPLAY TOP 15 EXTREME CASES
# ============================================================

print("\n========================================")
print("TOP 15 EXTREME PREDICTIONS")
print("========================================")


display_columns = [

    "subjectkey",
    "knee_side",

    "current_visit",
    "target_next_visit",

    "actual_womac",
    "improved_predicted_womac",

    "absolute_error",

    "visit_gap",
    "date_gap_days",

    "current_answered_items",
    "next_answered_items",

    "changed_items"
]


display_columns = [
    c for c in display_columns
    if c in extreme_detail.columns
]


if not extreme_detail.empty:

    print(
        extreme_detail[
            display_columns
        ].head(15).round(2).to_string(
            index=False
        )
    )

else:

    print("No prediction errors above 30 points.")


# ============================================================
# 24. REPORT COMPLETION
# ============================================================

print("\n========================================")
print("AUDIT REPORTS SAVED")
print("========================================")

print(summary_path)

print(detail_path)

print(answers_path)

print("\nExtreme-case audit completed successfully.")
