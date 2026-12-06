from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

PAIN = [f"pain_{{side}}kn{i}" for i in range(1, 6)]
STIFF = [f"stiff_{{side}}kn{i}" for i in range(1, 3)]
FUNCTION = [f"diff_{{side}}kn{i}" for i in range(1, 18)]
QUESTION_TEMPLATE = PAIN + STIFF + FUNCTION
GENERIC_QUESTIONS = [f"pain_{i}" for i in range(1, 6)] + [f"stiffness_{i}" for i in range(1, 3)] + [f"function_{i}" for i in range(1, 18)]
FEATURES = ["age_years", "sex", "knee_side"] + GENERIC_QUESTIONS


def read_oai_csv(path: Path) -> pd.DataFrame:
    """OAI exports have a descriptive metadata row immediately after the header."""
    df = pd.read_csv(path, dtype=str, low_memory=False)
    if len(df) and str(df.iloc[0].get("subjectkey", "")).strip().lower() in {"the ndar global unique identifier (guid) for research subject", "subjectkey"}:
        df = df.iloc[1:].copy()
    return df.reset_index(drop=True)


def visit_number(value):
    match = re.search(r"(\d+)", str(value))
    return int(match.group(1)) if match else np.nan


def main():
    questionnaire_path = RAW / "oai_koos_womac01.csv"
    enrollee_path = RAW / "oai_enrollee01.csv"
    if not questionnaire_path.exists() or not enrollee_path.exists():
        raise FileNotFoundError("Place both supplied CSV files in data/raw/ before running this script.")

    q = read_oai_csv(questionnaire_path)
    e = read_oai_csv(enrollee_path)

    # Use the enrollee file for the participant-level demographic sex field.
    # Age is taken from the questionnaire visit because it changes over follow-up.
    e = e[["subjectkey", "sex"]].drop_duplicates("subjectkey")
    q = q.merge(e, on="subjectkey", how="inner", suffixes=("_questionnaire", "_enrollee"))
    if "sex_enrollee" in q.columns:
        q["sex"] = q["sex_enrollee"].where(q["sex_enrollee"].notna(), q.get("sex_questionnaire"))

    q["age_years"] = pd.to_numeric(q["ageyears"], errors="coerce")
    q["visit_number"] = q["visit"].map(visit_number)
    q["interview_date_parsed"] = pd.to_datetime(q["interview_date"], errors="coerce")

    for side in ["r", "l"]:
        for template in QUESTION_TEMPLATE:
            col = template.format(side=side)
            q[col] = pd.to_numeric(q[col], errors="coerce")
            # Values outside the OAI response range are treated as invalid/missing.
            q.loc[~q[col].between(0, 4), col] = np.nan

    # Long format: one row per participant, visit and knee.
    records = []
    for side, side_name in [("r", "right"), ("l", "left")]:
        actual_cols = [x.format(side=side) for x in QUESTION_TEMPLATE]
        for _, row in q.iterrows():
            answers = row[actual_cols].to_numpy(dtype=float)
            rec = {
                "subjectkey": row["subjectkey"],
                "visit": row["visit"],
                "visit_number": row["visit_number"],
                "interview_date": row["interview_date"],
                "age_years": row["age_years"],
                "sex": row["sex"],
                "knee_side": side_name,
                "answered_items": int(np.isfinite(answers).sum()),
                "womac_total_current": float(np.nansum(answers)) if np.isfinite(answers).all() else np.nan,
            }
            rec.update({generic: row[actual] for generic, actual in zip(GENERIC_QUESTIONS, actual_cols)})
            records.append(rec)
    long_df = pd.DataFrame(records)
    long_df = long_df.sort_values(["subjectkey", "knee_side", "visit_number", "interview_date"], na_position="last")

    # Predict the next recorded visit's WOMAC total from the current visit.
    # This avoids the circular task of predicting a score calculated from the same 24 inputs.
    paired = []
    for (_, _), group in long_df.groupby(["subjectkey", "knee_side"], sort=False):
        group = group.reset_index(drop=True)
        for i in range(len(group) - 1):
            current = group.iloc[i]
            future = group.iloc[i + 1]
            if pd.isna(current["visit_number"]) or pd.isna(future["visit_number"]):
                continue
            if future["visit_number"] <= current["visit_number"]:
                continue
            if pd.isna(future["womac_total_current"]):
                continue
            # Require at least 18 of 24 current answers; remaining missing inputs are imputed in training.
            if current["answered_items"] < 18:
                continue
            row = {feature: current[feature] for feature in FEATURES}
            row.update({
                "subjectkey": current["subjectkey"],
                "current_visit": current["visit"],
                "target_next_visit": future["visit"],
                "target_womac_total": future["womac_total_current"],
                "current_answered_items": current["answered_items"],
            })
            paired.append(row)

    pairs = pd.DataFrame(paired)
    if pairs.empty:
        raise ValueError("No longitudinal pairs found. Check visit and WOMAC columns in the source files.")
    pairs.to_csv(OUT / "longitudinal_womac_pairs.csv", index=False)

    # Also export the cleaned participant/visit/knee table for audit and scoring.
    long_df.to_csv(OUT / "cleaned_womac_long.csv", index=False)

    summary = {
        "questionnaire_rows_after_metadata_removal": int(len(q)),
        "enrollee_participants": int(e.subjectkey.nunique()),
        "matched_questionnaire_participants": int(q.subjectkey.nunique()),
        "long_format_rows": int(len(long_df)),
        "longitudinal_training_pairs": int(len(pairs)),
        "unique_participants_in_pairs": int(pairs.subjectkey.nunique()),
        "features": FEATURES,
        "target": "next recorded visit WOMAC total (0-96)",
        "current_min_answers_required": 18,
    }
    pd.Series(summary, dtype=object).to_json(OUT / "data_summary.json", indent=2)
    print(pd.Series(summary).to_string())
    print(f"\nSaved: {OUT / 'longitudinal_womac_pairs.csv'}")

if __name__ == "__main__":
    main()
