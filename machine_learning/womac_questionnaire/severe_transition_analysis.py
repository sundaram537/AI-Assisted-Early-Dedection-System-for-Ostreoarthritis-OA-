
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports" / "baseline_comparison_predictions.csv"
)

CLEANED_FILE = (
    ROOT / "data" / "processed" / "cleaned_womac_long.csv"
)

REPORT_DIR = ROOT / "reports"

PAIN = [f"pain_{i}" for i in range(1, 6)]
STIFFNESS = [f"stiffness_{i}" for i in range(1, 3)]
FUNCTION = [f"function_{i}" for i in range(1, 18)]

ITEMS = PAIN + STIFFNESS + FUNCTION

KEYS = ["subjectkey", "knee_side"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, candidates, description):

    for col in candidates:
        if col in data.columns:
            return col

    raise ValueError(
        f"Cannot find {description}. "
        f"Available columns: {data.columns.tolist()}"
    )


def score_group(score):

    if pd.isna(score):
        return "Unknown"

    score = float(score)

    if 0 <= score <= 10:
        return "Low"

    elif 10 < score <= 40:
        return "Moderate"

    elif 40 < score <= 96:
        return "Severe"

    return "Invalid"


def complete_score(data, columns):

    return data[columns].sum(
        axis=1,
        min_count=len(columns)
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

print("Loading OAI questionnaire and prediction data...")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not CLEANED_FILE.exists():
    raise FileNotFoundError(CLEANED_FILE)

pred = pd.read_csv(PREDICTIONS_FILE)

clean = pd.read_csv(CLEANED_FILE)

print("Prediction records:", len(pred))
print("Questionnaire records:", len(clean))


# ============================================================
# 4. IDENTIFY VISIT COLUMN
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

prediction_required = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit",
    "actual_womac",
    "improved_predicted_womac"
]

for col in prediction_required:

    if col not in pred.columns:
        raise ValueError(
            f"Missing prediction column: {col}"
        )


clean_required = (
    KEYS + [visit_col] + ITEMS
)

for col in clean_required:

    if col not in clean.columns:
        raise ValueError(
            f"Missing questionnaire column: {col}"
        )


# ============================================================
# 6. PREPARE PREDICTION DATA
# ============================================================

pred = pred.copy()

for col in [
    "actual_womac",
    "improved_predicted_womac"
]:

    pred[col] = pd.to_numeric(
        pred[col],
        errors="coerce"
    )


pred = pred.dropna(
    subset=[
        "actual_womac",
        "improved_predicted_womac"
    ]
).copy()


for col in [
    "current_visit",
    "target_next_visit"
]:

    pred[col] = (
        pred[col].astype(str).str.strip()
    )


pred["prediction_error"] = (
    pred["improved_predicted_womac"]
    - pred["actual_womac"]
)

pred["absolute_error"] = (
    pred["prediction_error"].abs()
)


# ============================================================
# 7. PREPARE QUESTIONNAIRE DATA
# ============================================================

clean = clean.copy()

clean[visit_col] = (
    clean[visit_col].astype(str).str.strip()
)

for col in ITEMS:

    clean[col] = pd.to_numeric(
        clean[col],
        errors="coerce"
    )


if date_col:

    clean[date_col] = pd.to_datetime(
        clean[date_col],
        errors="coerce"
    )


# Answer completeness.
clean["answered_items"] = (
    clean[ITEMS].notna().sum(axis=1)
)


# Total WOMAC score only for complete questionnaires.
clean["womac_total"] = (
    clean[ITEMS].sum(
        axis=1,
        min_count=24
    )
)


# Domain scores.
clean["pain_score"] = (
    complete_score(clean, PAIN)
)

clean["stiffness_score"] = (
    complete_score(clean, STIFFNESS)
)

clean["function_score"] = (
    complete_score(clean, FUNCTION)
)


# ============================================================
# 8. CHECK DUPLICATES
# ============================================================

duplicates = clean.duplicated(
    ["subjectkey", "knee_side", visit_col]
)

if duplicates.any():

    raise ValueError(
        "Duplicate participant/knee/visit records found."
    )

print("Duplicate questionnaire records: 0")


# ============================================================
# 9. BUILD CURRENT VISIT TABLE
# ============================================================

selected = (
    KEYS
    + [visit_col]
    + ITEMS
    + [
        "answered_items",
        "womac_total",
        "pain_score",
        "stiffness_score",
        "function_score"
    ]
)

if date_col:
    selected.append(date_col)


current = clean[selected].copy()


current_rename = {
    visit_col: "current_visit",
    "answered_items": "current_answered_items",
    "womac_total": "current_womac",
    "pain_score": "current_pain",
    "stiffness_score": "current_stiffness",
    "function_score": "current_function"
}


for col in ITEMS:
    current_rename[col] = f"current_{col}"


if date_col:
    current_rename[date_col] = "current_date"


current = current.rename(
    columns=current_rename
)


# ============================================================
# 10. BUILD NEXT VISIT TABLE
# ============================================================

following = clean[selected].copy()


next_rename = {
    visit_col: "target_next_visit",
    "answered_items": "next_answered_items",
    "womac_total": "next_womac",
    "pain_score": "next_pain",
    "stiffness_score": "next_stiffness",
    "function_score": "next_function"
}


for col in ITEMS:
    next_rename[col] = f"next_{col}"


if date_col:
    next_rename[date_col] = "next_date"


following = following.rename(
    columns=next_rename
)


# ============================================================
# 11. MERGE VISITS
# ============================================================

print("Matching current and next visit records...")

df = pred.merge(
    current,
    on=[
        "subjectkey",
        "knee_side",
        "current_visit"
    ],
    how="left",
    validate="many_to_one"
)


df = df.merge(
    following,
    on=[
        "subjectkey",
        "knee_side",
        "target_next_visit"
    ],
    how="left",
    validate="many_to_one"
)


# ============================================================
# 12. VALIDATE TARGET SCORE
# ============================================================

df["target_score_difference"] = (
    df["actual_womac"] - df["next_womac"]
)


matched = df["next_womac"].notna()

mismatches = int(
    (
        df.loc[
            matched,
            "target_score_difference"
        ].abs() > 0.001
    ).sum()
)


print("Target score mismatches:", mismatches)

if mismatches:
    raise ValueError(
        "Target WOMAC scores do not match original data."
    )


# ============================================================
# 13. CALCULATE SCORE TRANSITIONS
# ============================================================

df["current_group"] = (
    df["current_womac"].apply(score_group)
)

df["next_group"] = (
    df["next_womac"].apply(score_group)
)

df["transition"] = (
    df["current_group"]
    + " -> "
    + df["next_group"]
)


df["womac_change"] = (
    df["next_womac"] - df["current_womac"]
)


df["prediction_transition_error"] = (
    df["improved_predicted_womac"]
    - df["next_womac"]
)


# Date gap.
if date_col:

    df["date_gap_days"] = (
        df["next_date"] - df["current_date"]
    ).dt.days

else:

    df["date_gap_days"] = np.nan


# ============================================================
# 14. CREATE VALID TRANSITION DATASET
# ============================================================

valid = df.dropna(
    subset=[
        "current_womac",
        "next_womac",
        "improved_predicted_womac"
    ]
).copy()


print("Valid complete transitions:", len(valid))


# ============================================================
# 15. TRANSITION SUMMARY
# ============================================================

transition_summary = (
    valid.groupby(
        ["current_group", "next_group"],
        observed=True
    )
    .agg(
        records=("subjectkey", "size"),
        participants=("subjectkey", "nunique"),
        mean_current_womac=("current_womac", "mean"),
        mean_next_womac=("next_womac", "mean"),
        mean_womac_change=("womac_change", "mean"),
        mean_absolute_error=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        mean_date_gap_days=("date_gap_days", "mean")
    )
    .reset_index()
)


transition_summary["transition"] = (
    transition_summary["current_group"]
    + " -> "
    + transition_summary["next_group"]
)


# ============================================================
# 16. TRANSITION FREQUENCY
# ============================================================

transition_counts = (
    valid.groupby(
        "transition",
        observed=True
    )
    .agg(
        records=("subjectkey", "size"),
        participants=("subjectkey", "nunique")
    )
    .reset_index()
    .sort_values(
        "records",
        ascending=False
    )
)


transition_counts["percentage"] = (
    transition_counts["records"]
    / len(valid) * 100
)


# ============================================================
# 17. DOMAIN CHANGE ANALYSIS
# ============================================================

domain_data = valid.copy()


domain_data["pain_change"] = (
    domain_data["next_pain"]
    - domain_data["current_pain"]
)

domain_data["stiffness_change"] = (
    domain_data["next_stiffness"]
    - domain_data["current_stiffness"]
)

domain_data["function_change"] = (
    domain_data["next_function"]
    - domain_data["current_function"]
)


domain_summary = (
    domain_data.groupby(
        "transition",
        observed=True
    )
    .agg(
        records=("subjectkey", "size"),

        mean_pain_change=("pain_change", "mean"),

        mean_stiffness_change=(
            "stiffness_change",
            "mean"
        ),

        mean_function_change=(
            "function_change",
            "mean"
        ),

        median_absolute_error=(
            "absolute_error",
            "median"
        ),

        mean_absolute_error=(
            "absolute_error",
            "mean"
        )
    )
    .reset_index()
)


# ============================================================
# 18. SEVERE TRANSITION MODEL ERRORS
# ============================================================

severe_transitions = valid[
    (
        valid["current_group"] != "Severe"
    )
    &
    (
        valid["next_group"] == "Severe"
    )
].copy()


severe_transitions["prediction_direction"] = np.select(
    [
        severe_transitions["prediction_error"] < 0,
        severe_transitions["prediction_error"] > 0
    ],
    [
        "Underprediction",
        "Overprediction"
    ],
    default="Exact"
)


severe_error_summary = (
    severe_transitions.groupby(
        "transition",
        observed=True
    )
    .agg(
        records=("subjectkey", "size"),
        participants=("subjectkey", "nunique"),
        mean_actual_womac=("actual_womac", "mean"),
        mean_predicted_womac=(
            "improved_predicted_womac",
            "mean"
        ),
        mean_absolute_error=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        underprediction_count=(
            "prediction_direction",
            lambda x: (x == "Underprediction").sum()
        ),
        overprediction_count=(
            "prediction_direction",
            lambda x: (x == "Overprediction").sum()
        )
    )
    .reset_index()
)


# ============================================================
# 19. ITEM-LEVEL CHANGE ANALYSIS
# ============================================================

item_rows = []

for _, row in valid.iterrows():

    record = {
        "subjectkey": row["subjectkey"],
        "knee_side": row["knee_side"],
        "current_visit": row["current_visit"],
        "target_next_visit": row["target_next_visit"],
        "transition": row["transition"],
        "absolute_error": row["absolute_error"]
    }

    for item in ITEMS:

        current_value = row[f"current_{item}"]
        next_value = row[f"next_{item}"]

        if pd.notna(current_value) and pd.notna(next_value):

            record[f"{item}_change"] = (
                next_value - current_value
            )

        else:

            record[f"{item}_change"] = np.nan

    item_rows.append(record)


item_changes = pd.DataFrame(item_rows)


# Summarize item changes for transitions into severe.
if not item_changes.empty:

    severe_item_changes = item_changes[
        item_changes["transition"].isin(
            severe_transitions["transition"].unique()
        )
    ].copy()

    item_summary_rows = []

    for item in ITEMS:

        col = f"{item}_change"

        item_summary_rows.append({

            "Questionnaire_Item": item,

            "Records": severe_item_changes[col].count(),

            "Mean_Change": severe_item_changes[col].mean(),

            "Mean_Absolute_Change": (
                severe_item_changes[col].abs().mean()
            ),

            "Increased_Responses": (
                (severe_item_changes[col] > 0).sum()
            ),

            "Decreased_Responses": (
                (severe_item_changes[col] < 0).sum()
            )

        })

    item_summary = pd.DataFrame(
        item_summary_rows
    )

else:

    item_summary = pd.DataFrame()


# ============================================================
# 20. CREATE TRANSITION DETAILS
# ============================================================

detail_columns = [

    "subjectkey",
    "knee_side",

    "current_visit",
    "target_next_visit",

    "current_group",
    "next_group",
    "transition",

    "current_womac",
    "next_womac",
    "womac_change",

    "actual_womac",
    "improved_predicted_womac",

    "prediction_error",
    "absolute_error",

    "current_answered_items",
    "next_answered_items",

    "current_pain",
    "next_pain",
    "pain_change",

    "current_stiffness",
    "next_stiffness",
    "stiffness_change",

    "current_function",
    "next_function",
    "function_change",

    "date_gap_days"
]


detail_columns = [
    c for c in detail_columns
    if c in valid.columns
]


transition_details = valid[
    detail_columns
].copy()


transition_details = transition_details.sort_values(
    "absolute_error",
    ascending=False
)


# ============================================================
# 21. SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


files = {

    "severe_transition_summary.csv": transition_summary,

    "severe_transition_counts.csv": transition_counts,

    "severe_transition_details.csv": transition_details,

    "severe_transition_domain_changes.csv": domain_summary,

    "severe_transition_model_errors.csv": severe_error_summary,

    "severe_transition_item_changes.csv": item_summary

}


for filename, data in files.items():

    path = REPORT_DIR / filename

    data.to_csv(
        path,
        index=False
    )


# ============================================================
# 22. DISPLAY RESULTS
# ============================================================

print("\n============================================")
print("SEVERE WOMAC TRANSITION ANALYSIS")
print("============================================")

print("Total prediction records:", len(df))

print("Valid complete transitions:", len(valid))

print(
    "Transitions into severe:",
    len(severe_transitions)
)

print(
    "Participants entering severe group:",
    severe_transitions["subjectkey"].nunique()
)


print("\n============================================")
print("TRANSITION FREQUENCY")
print("============================================")

if not transition_counts.empty:

    print(
        transition_counts.round(2).to_string(
            index=False
        )
    )


print("\n============================================")
print("TRANSITIONS INTO SEVERE")
print("============================================")

if not severe_error_summary.empty:

    print(
        severe_error_summary.round(2).to_string(
            index=False
        )
    )

else:

    print("No transitions into severe group found.")


print("\n============================================")
print("DOMAIN CHANGES")
print("============================================")

if not domain_summary.empty:

    print(
        domain_summary.round(2).to_string(
            index=False
        )
    )


print("\n============================================")
print("LARGEST ITEM CHANGES IN SEVERE TRANSITIONS")
print("============================================")

if not item_summary.empty:

    print(
        item_summary.sort_values(
            "Mean_Absolute_Change",
            ascending=False
        ).head(10).round(2).to_string(
            index=False
        )
    )


print("\n============================================")
print("REPORTS SAVED")
print("============================================")

for filename in files:

    print(REPORT_DIR / filename)


print("\nSevere transition analysis completed.")
