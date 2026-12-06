
import pandas as pd

FILE = "data/processed/longitudinal_womac_pairs.csv"

df = pd.read_csv(FILE)

items = (
    [f"pain_{i}" for i in range(1, 6)]
    + [f"stiffness_{i}" for i in range(1, 3)]
    + [f"function_{i}" for i in range(1, 18)]
)

print("\n========== DATASET VALIDATION ==========")
print("Dataset shape:", df.shape)

# 1. Check valid questionnaire answer ranges
print("\n1. INVALID QUESTIONNAIRE ANSWERS")

invalid = {}
for col in items:
    values = df[col].dropna()
    count = ((values < 0) | (values > 4) | (values % 1 != 0)).sum()
    if count:
        invalid[col] = int(count)

print(invalid if invalid else "No invalid answers found.")

# 2. Missing questionnaire answers
print("\n2. INCOMPLETE QUESTIONNAIRES")

missing_count = df[items].isna().sum(axis=1)

print("Complete questionnaires:", (missing_count == 0).sum())
print("Incomplete questionnaires:", (missing_count > 0).sum())
print("Missing 1-5 answers:", missing_count.between(1, 5).sum())
print("Missing more than 5 answers:", (missing_count > 5).sum())

# 3. Target score validation
print("\n3. TARGET SCORE VALIDATION")

target = df["target_womac_total"]

print("Missing targets:", target.isna().sum())
print("Below 0:", (target < 0).sum())
print("Above 96:", (target > 96).sum())
print("Non-integer targets:", ((target.dropna() % 1) != 0).sum())

# 4. Duplicate participant / visit / knee records
print("\n4. DUPLICATE RECORDS")

keys = ["subjectkey", "current_visit", "knee_side"]

print("Duplicate records:", df.duplicated(subset=keys).sum())

# 5. Chronological visit pairing
print("\n5. VISIT PAIRING")

def visit_number(value):
    try:
        return int(str(value).replace("V", ""))
    except ValueError:
        return None

current_num = df["current_visit"].apply(visit_number)
target_num = df["target_next_visit"].apply(visit_number)

print("Invalid visit labels:", (current_num.isna() | target_num.isna()).sum())
print("Target visit not later than current visit:",
      (target_num <= current_num).sum())

print("\nVisit pair counts:")
print(
    df.groupby(["current_visit", "target_next_visit"])
      .size()
      .to_string()
)

# 6. Summary of incomplete records by knee
print("\n6. INCOMPLETE RECORDS BY KNEE")

print(
    df.assign(missing_answers=missing_count)
      .groupby("knee_side")["missing_answers"]
      .agg(
          total_records="count",
          incomplete_records=lambda x: (x > 0).sum()
      )
)

print("\n========== VALIDATION COMPLETED ==========")
