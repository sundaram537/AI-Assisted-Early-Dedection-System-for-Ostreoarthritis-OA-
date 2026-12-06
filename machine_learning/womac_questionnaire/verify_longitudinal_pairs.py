
import pandas as pd

ROOT = "data/processed/"

clean = pd.read_csv(ROOT + "cleaned_womac_long.csv")
pairs = pd.read_csv(ROOT + "longitudinal_womac_pairs.csv")

clean["visit_number"] = pd.to_numeric(clean["visit_number"])
clean["interview_date"] = pd.to_datetime(
    clean["interview_date"], errors="coerce"
)

clean = clean.sort_values(
    ["subjectkey", "knee_side", "visit_number", "interview_date"],
    na_position="last"
)

expected = []

for (_, _), group in clean.groupby(
    ["subjectkey", "knee_side"], sort=False
):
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

        if current["answered_items"] < 18:
            continue

        expected.append({
            "subjectkey": current["subjectkey"],
            "knee_side": current["knee_side"],
            "current_visit": current["visit"],
            "expected_target_visit": future["visit"],
            "expected_target_score": future["womac_total_current"]
        })

expected = pd.DataFrame(expected)

actual = pairs.merge(
    expected,
    on=["subjectkey", "knee_side", "current_visit"],
    how="left",
    validate="one_to_one"
)

print("\n========== LONGITUDINAL PAIR VERIFICATION ==========")

print("Expected pairs:", len(expected))
print("Actual pairs:", len(pairs))
print("Missing expected matches:",
      actual["expected_target_visit"].isna().sum())

valid = actual["expected_target_visit"].notna()

wrong_visit = (
    actual.loc[valid, "target_next_visit"]
    != actual.loc[valid, "expected_target_visit"]
)

wrong_score = (
    actual.loc[valid, "target_womac_total"]
    != actual.loc[valid, "expected_target_score"]
)

print("Incorrect target visits:", wrong_visit.sum())
print("Incorrect target scores:", wrong_score.sum())

print("\n========== FINAL RESULT ==========")

if (
    len(expected) == len(pairs)
    and valid.all()
    and wrong_visit.sum() == 0
    and wrong_score.sum() == 0
):
    print("PASS: All longitudinal pairs match the cleaned dataset.")
else:
    print("WARNING: Differences found. Investigate before retraining.")

print("\n========== COMPLETED ==========")
