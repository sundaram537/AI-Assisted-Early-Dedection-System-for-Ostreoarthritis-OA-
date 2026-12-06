
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

input_file = "results/model_training/test_predictions.csv"

output_dir = "results/participant_level_evaluation"
os.makedirs(output_dir, exist_ok=True)

label_mapping = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
}

class_names = ["Healthy", "Early", "Moderate", "Severe"]

# ==========================================================
# 2. LOAD DATA
# ==========================================================

df = pd.read_csv(input_file)

required_columns = [
    "participant_group",
    "severity",
    "actual_label",
    "predicted_label"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in prediction data.")

df["actual_label"] = df["actual_label"].astype(int)
df["predicted_label"] = df["predicted_label"].astype(int)

print("\n========== PARTICIPANT-LEVEL EVALUATION ==========")

print("Total records:", len(df))
print("Unique participants:", df["participant_group"].nunique())

# ==========================================================
# 3. VERIFY PARTICIPANT LABELS
# ==========================================================

actual_counts = df.groupby("participant_group")["actual_label"].nunique()

if (actual_counts != 1).any():
    raise ValueError(
        "Some participants have inconsistent actual severity labels."
    )

# Check number of observations per participant
record_counts = df.groupby("participant_group").size()

print("\nRecords per participant:")
print(record_counts.value_counts().sort_index().to_string())

# ==========================================================
# 4. PARTICIPANT-LEVEL MAJORITY VOTING
# ==========================================================

def majority_vote(series):
    counts = series.value_counts()

    # A tie occurs when two or more classes share the maximum count.
    winners = counts[counts == counts.max()].index.tolist()

    if len(winners) > 1:
        return None

    return int(winners[0])


participant_df = (
    df.groupby("participant_group")
    .agg(
        actual_label=("actual_label", "first"),
        actual_severity=("severity", "first"),
        total_records=("predicted_label", "size"),
        correct_records=(
            "predicted_label",
            lambda x: (
                x.values == df.loc[x.index, "actual_label"].values
            ).sum()
        ),
        incorrect_records=(
            "predicted_label",
            lambda x: (
                x.values != df.loc[x.index, "actual_label"].values
            ).sum()
        ),
        predicted_classes=("predicted_label", majority_vote),
        distinct_predictions=("predicted_label", "nunique")
    )
    .reset_index()
)

# Identify tied votes
participant_df["vote_result"] = participant_df[
    "predicted_classes"
].apply(
    lambda x: "Tie" if pd.isna(x) else "Decided"
)

participant_df["predicted_severity"] = (
    participant_df["predicted_classes"]
    .map(label_mapping)
)

# Correctness for decided participants
participant_df["participant_result"] = "Tie"

decided_mask = participant_df["vote_result"] == "Decided"

participant_df.loc[
    decided_mask,
    "participant_result"
] = (
    participant_df.loc[decided_mask, "actual_label"].astype(int)
    ==
    participant_df.loc[decided_mask, "predicted_classes"].astype(int)
).map({
    True: "Correct",
    False: "Incorrect"
})

# ==========================================================
# 5. PARTICIPANT-LEVEL SUMMARY
# ==========================================================

total_participants = len(participant_df)

decided_df = participant_df[
    participant_df["vote_result"] == "Decided"
].copy()

tie_df = participant_df[
    participant_df["vote_result"] == "Tie"
].copy()

correct_participants = len(
    decided_df[decided_df["participant_result"] == "Correct"]
)

incorrect_participants = len(
    decided_df[decided_df["participant_result"] == "Incorrect"]
)

tie_count = len(tie_df)

coverage = (
    len(decided_df) / total_participants
    if total_participants > 0 else 0
)

decided_accuracy = (
    correct_participants / len(decided_df)
    if len(decided_df) > 0 else 0
)

# Conservative accuracy counts tied participants as incorrect.
conservative_accuracy = (
    correct_participants / total_participants
    if total_participants > 0 else 0
)

print("\n========== PARTICIPANT-LEVEL RESULTS ==========")

print("Total participants:", total_participants)
print("Participants with decided predictions:", len(decided_df))
print("Participants with tied predictions:", tie_count)
print("Correct participants:", correct_participants)
print("Incorrect participants:", incorrect_participants)

print(f"\nPrediction coverage: {coverage:.4f}")
print(f"Accuracy among decided participants: {decided_accuracy:.4f}")
print(f"Conservative accuracy (ties count as incorrect): {conservative_accuracy:.4f}")

# ==========================================================
# 6. RECORD-LEVEL VS PARTICIPANT-LEVEL COMPARISON
# ==========================================================

record_accuracy = accuracy_score(
    df["actual_label"],
    df["predicted_label"]
)

comparison_df = pd.DataFrame([
    {
        "Evaluation": "Record-level",
        "Accuracy": record_accuracy,
        "Coverage": 1.0
    },
    {
        "Evaluation": "Participant-level (decided only)",
        "Accuracy": decided_accuracy,
        "Coverage": coverage
    },
    {
        "Evaluation": "Participant-level (ties count as incorrect)",
        "Accuracy": conservative_accuracy,
        "Coverage": 1.0
    }
])

print("\n========== EVALUATION COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))

comparison_df.to_csv(
    os.path.join(output_dir, "evaluation_comparison.csv"),
    index=False
)

# ==========================================================
# 7. SAVE PARTICIPANT PREDICTIONS
# ==========================================================

participant_df.to_csv(
    os.path.join(output_dir, "participant_predictions.csv"),
    index=False
)

# Save tied participants separately
tie_df.to_csv(
    os.path.join(output_dir, "tied_participants.csv"),
    index=False
)

# ==========================================================
# 8. PARTICIPANT-LEVEL CLASSIFICATION REPORT
# ==========================================================

if len(decided_df) > 0:

    report = classification_report(
        decided_df["actual_label"],
        decided_df["predicted_classes"].astype(int),
        labels=[0, 1, 2, 3],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        os.path.join(output_dir, "participant_classification_report.csv")
    )

    # Confusion matrix for decided participants
    cm = confusion_matrix(
        decided_df["actual_label"],
        decided_df["predicted_classes"].astype(int),
        labels=[0, 1, 2, 3]
    )

    print("\n========== PARTICIPANT CONFUSION MATRIX ==========")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    ax.set_title("Participant-Level Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "participant_confusion_matrix.png"),
        dpi=300
    )

    plt.close()

else:
    print("\nNo participants had a decided majority prediction.")

# ==========================================================
# 9. PLOT EVALUATION COMPARISON
# ==========================================================

plot_df = comparison_df.set_index("Evaluation")["Accuracy"]

fig, ax = plt.subplots(figsize=(10, 5))

plot_df.plot(kind="bar", ax=ax)

ax.set_title("Record-Level vs Participant-Level Accuracy")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.set_xlabel("Evaluation Method")

plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "accuracy_comparison.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 10. FINAL SUMMARY
# ==========================================================

print("\n========== FINAL SUMMARY ==========")

print("Record-level accuracy:", round(record_accuracy, 4))
print("Participant-level decided accuracy:", round(decided_accuracy, 4))
print("Participant-level conservative accuracy:", round(conservative_accuracy, 4))
print("Tied participants:", tie_count)

print("\nParticipant-level evaluation completed successfully.")
print("Results saved in:", output_dir)
