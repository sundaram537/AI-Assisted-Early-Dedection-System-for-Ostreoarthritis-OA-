
import pandas as pd

df = pd.read_csv("data/processed/longitudinal_womac_pairs.csv")

df["current_num"] = df["current_visit"].str.replace("V", "", regex=False).astype(int)
df["target_num"] = df["target_next_visit"].str.replace("V", "", regex=False).astype(int)

df = df.sort_values(
    ["subjectkey", "knee_side", "current_num"]
).copy()

# Find the next recorded current visit for each participant and knee
df["next_recorded_visit"] = (
    df.groupby(["subjectkey", "knee_side"])["current_visit"].shift(-1)
)

df["next_recorded_num"] = (
    df.groupby(["subjectkey", "knee_side"])["current_num"].shift(-1)
)

# Compare the target visit with the next recorded visit
check = df[df["next_recorded_visit"].notna()].copy()

check["correct_pair"] = (
    check["target_num"] == check["next_recorded_num"]
)

print("\n========== NEXT VISIT SEQUENCE CHECK ==========")

print("Records checked:", len(check))
print("Correct next-visit pairs:", check["correct_pair"].sum())
print("Incorrect next-visit pairs:", (~check["correct_pair"]).sum())

if (~check["correct_pair"]).any():
    print("\nExamples of incorrect pairs:")
    print(
        check.loc[
            ~check["correct_pair"],
            [
                "subjectkey",
                "knee_side",
                "current_visit",
                "target_next_visit",
                "next_recorded_visit"
            ]
        ].head(20).to_string(index=False)
    )
else:
    print("\nAll checked pairs match the next recorded visit.")

print("\n========== CHECK COMPLETED ==========")
