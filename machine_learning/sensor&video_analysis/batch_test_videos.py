
import os
import json
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# CONFIGURATION
# ============================================================

TEST_FILE = "results/data_preparation/test_dataset.csv"
REPORT_FILE = "outputs/pose_quality_report.csv"
MODEL_FILE = "models/best_model.pkl"

OUTPUT_DIR = "results/video_batch_evaluation"

SAMPLED_FRAMES = 5
MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.5

CLASS_NAMES = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe",
}

LABELS = [0, 1, 2, 3]

LANDMARKS = {
    "left_hip_visibility": 23,
    "right_hip_visibility": 24,
    "left_knee_visibility": 25,
    "right_knee_visibility": 26,
    "left_ankle_visibility": 27,
    "right_ankle_visibility": 28,
}

BASE_FEATURES = [
    "detection_rate",
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",
]

# ============================================================
# LOAD DATA
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" BATCH VIDEO MODEL EVALUATION")
print("======================================")

test_df = pd.read_csv(TEST_FILE)
report_df = pd.read_csv(REPORT_FILE)

model = joblib.load(MODEL_FILE)

print("Model loaded:", type(model).__name__)
print("Test records:", len(test_df))

if len(test_df) != 32:
    raise ValueError(
        f"Expected 32 held-out records, found {len(test_df)}"
    )

# Use the exact feature order expected by the trained model.
if hasattr(model, "feature_names_in_"):
    MODEL_FEATURES = list(model.feature_names_in_)
else:
    MODEL_FEATURES = [
        "detection_rate",
        "left_hip_visibility",
        "right_hip_visibility",
        "left_knee_visibility",
        "right_knee_visibility",
        "left_ankle_visibility",
        "right_ankle_visibility",
        "hip_visibility_difference",
        "knee_visibility_difference",
        "ankle_visibility_difference",
    ]

print("Model input features:", MODEL_FEATURES)

# ============================================================
# MATCH TEST RECORDS TO ORIGINAL VIDEO PATHS
# ============================================================

report_df["participant_id_num"] = pd.to_numeric(
    report_df["participant_id"]
).astype(int)

test_df["participant_id_num"] = pd.to_numeric(
    test_df["participant_id"]
).astype(int)

used_report_indices = set()
matched_records = []

print("\nMatching held-out records to original videos...")

for _, test_row in test_df.iterrows():

    candidates = report_df[
        (report_df["severity"] == test_row["severity"])
        &
        (
            report_df["participant_id_num"]
            == test_row["participant_id_num"]
        )
    ].copy()

    # Match the original seven extraction values.
    matching_indices = []

    for report_index, report_row in candidates.iterrows():

        if report_index in used_report_indices:
            continue

        matches = True

        for feature in BASE_FEATURES:

            original_value = float(report_row[feature])
            test_value = float(test_row[feature])

            if not np.isclose(
                original_value,
                test_value,
                atol=0.000001
            ):
                matches = False
                break

        if matches:
            matching_indices.append(report_index)

    if not matching_indices:
        raise ValueError(
            "Could not match test record: "
            + str(test_row["participant_group"])
        )

    # If identical feature records exist, use the next
    # unused matching record in sequence order.
    matching_indices.sort(
        key=lambda idx: str(report_df.loc[idx, "sequence"])
    )

    selected_index = matching_indices[0]
    used_report_indices.add(selected_index)

    original_row = report_df.loc[selected_index]

    video_path = os.path.normpath(
        str(original_row["video"])
    )

    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            "Video not found: " + video_path
        )

    matched_records.append({
        "participant_group": test_row["participant_group"],
        "participant_id": test_row["participant_id"],
        "actual_severity": test_row["severity"],
        "actual_label": int(test_row["severity_label"]),
        "sequence": original_row["sequence"],
        "video": video_path,
    })

print("Successfully matched:", len(matched_records))

if len(matched_records) != 32:
    raise ValueError("Not all 32 test videos were matched.")

# ============================================================
# EXTRACT FEATURES FROM A VIDEO
# ============================================================

def extract_video_features(video_path, pose):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open video: " + video_path
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(
            "Video contains no readable frames: " + video_path
        )

    sample_indices = np.linspace(
        0,
        total_frames - 1,
        SAMPLED_FRAMES,
        dtype=int
    )

    detections = 0

    visibility_values = {
        name: [] for name in LANDMARKS
    }

    for frame_index in sample_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success:
            continue

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = pose.process(rgb)

        if result.pose_landmarks:

            detections += 1

            for name, landmark_id in LANDMARKS.items():

                value = (
                    result.pose_landmarks
                    .landmark[landmark_id]
                    .visibility
                )

                visibility_values[name].append(value)

    cap.release()

    # Match the original audit script's rounding.
    features = {
        "detection_rate": round(
            detections / SAMPLED_FRAMES, 3
        )
    }

    for name, values in visibility_values.items():

        features[name] = (
            round(float(np.mean(values)), 3)
            if values else 0
        )

    # Derive the three asymmetry features.
    features["hip_visibility_difference"] = abs(
        features["left_hip_visibility"]
        - features["right_hip_visibility"]
    )

    features["knee_visibility_difference"] = abs(
        features["left_knee_visibility"]
        - features["right_knee_visibility"]
    )

    features["ankle_visibility_difference"] = abs(
        features["left_ankle_visibility"]
        - features["right_ankle_visibility"]
    )

    return features, detections

# ============================================================
# PROCESS ALL 32 VIDEOS
# ============================================================

video_results = []

print("\nStarting MediaPipe extraction...")
print("Frames sampled per video:", SAMPLED_FRAMES)
print("Model complexity:", MODEL_COMPLEXITY)

with mp.solutions.pose.Pose(
    static_image_mode=True,
    model_complexity=MODEL_COMPLEXITY,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE
) as pose:

    for number, item in enumerate(
        matched_records,
        start=1
    ):

        print(
            f"\nProcessing {number}/32: "
            f"{item['participant_group']} "
            f"{item['sequence']}"
        )

        features, detections = extract_video_features(
            item["video"],
            pose
        )

        X = pd.DataFrame(
            [[features[name] for name in MODEL_FEATURES]],
            columns=MODEL_FEATURES
        )

        prediction = int(model.predict(X)[0])

        probabilities = model.predict_proba(X)[0]

        result_row = {
            "participant_group": item["participant_group"],
            "participant_id": item["participant_id"],
            "sequence": item["sequence"],
            "video": item["video"],
            "actual_severity": item["actual_severity"],
            "predicted_severity": CLASS_NAMES[prediction],
            "actual_label": item["actual_label"],
            "predicted_label": prediction,
            "correct": (
                prediction == item["actual_label"]
            ),
            "frames_sampled": SAMPLED_FRAMES,
            "frames_detected": detections,
        }

        result_row.update(features)

        for class_id, probability in zip(
            model.classes_,
            probabilities
        ):

            class_name = CLASS_NAMES[int(class_id)]

            result_row[
                "prob_" + class_name
            ] = round(float(probability), 6)

        video_results.append(result_row)

        print(
            "Actual:", item["actual_severity"],
            "| Predicted:", CLASS_NAMES[prediction],
            "| Correct:", prediction == item["actual_label"]
        )

# ============================================================
# SAVE VIDEO-LEVEL RESULTS
# ============================================================

video_df = pd.DataFrame(video_results)

video_output = os.path.join(
    OUTPUT_DIR,
    "video_predictions.csv"
)

video_df.to_csv(video_output, index=False)

# ============================================================
# VIDEO-LEVEL EVALUATION
# ============================================================

y_true = video_df["actual_label"]
y_pred = video_df["predicted_label"]

video_metrics = {
    "evaluation_level": "Video",
    "records": len(video_df),
    "accuracy": accuracy_score(y_true, y_pred),
    "macro_precision": precision_score(
        y_true, y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
    "macro_recall": recall_score(
        y_true, y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
    "macro_f1": f1_score(
        y_true, y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
}

# ============================================================
# PARTICIPANT-LEVEL PROBABILITY AGGREGATION
# ============================================================

probability_columns = [
    "prob_Healthy",
    "prob_Early",
    "prob_Moderate",
    "prob_Severe",
]

participant_rows = []

for group, group_df in video_df.groupby(
    "participant_group"
):

    mean_probabilities = (
        group_df[probability_columns].mean()
    )

    predicted_class_name = mean_probabilities.idxmax()
    predicted_class_name = predicted_class_name.replace(
        "prob_", ""
    )

    predicted_class_id = {
        name: class_id
        for class_id, name in CLASS_NAMES.items()
    }[predicted_class_name]

    actual_class_id = int(
        group_df["actual_label"].iloc[0]
    )

    row = {
        "participant_group": group,
        "actual_severity": group_df[
            "actual_severity"
        ].iloc[0],
        "predicted_severity": predicted_class_name,
        "actual_label": actual_class_id,
        "predicted_label": predicted_class_id,
        "correct": (
            predicted_class_id == actual_class_id
        ),
        "videos_aggregated": len(group_df),
    }

    for column in probability_columns:
        row[column] = round(
            float(mean_probabilities[column]), 6
        )

    participant_rows.append(row)

participant_df = pd.DataFrame(participant_rows)

participant_output = os.path.join(
    OUTPUT_DIR,
    "participant_predictions.csv"
)

participant_df.to_csv(
    participant_output,
    index=False
)

# ============================================================
# PARTICIPANT-LEVEL EVALUATION
# ============================================================

participant_metrics = {
    "evaluation_level": "Participant",
    "records": len(participant_df),
    "accuracy": accuracy_score(
        participant_df["actual_label"],
        participant_df["predicted_label"]
    ),
    "macro_precision": precision_score(
        participant_df["actual_label"],
        participant_df["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
    "macro_recall": recall_score(
        participant_df["actual_label"],
        participant_df["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
    "macro_f1": f1_score(
        participant_df["actual_label"],
        participant_df["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
}

# ============================================================
# SAVE METRICS AND CONFUSION MATRICES
# ============================================================

metrics_df = pd.DataFrame([
    video_metrics,
    participant_metrics
])

metrics_output = os.path.join(
    OUTPUT_DIR,
    "evaluation_metrics.csv"
)

metrics_df.to_csv(
    metrics_output,
    index=False
)

video_cm = confusion_matrix(
    video_df["actual_label"],
    video_df["predicted_label"],
    labels=LABELS
)

participant_cm = confusion_matrix(
    participant_df["actual_label"],
    participant_df["predicted_label"],
    labels=LABELS
)

pd.DataFrame(
    video_cm,
    index=list(CLASS_NAMES.values()),
    columns=list(CLASS_NAMES.values())
).to_csv(
    os.path.join(OUTPUT_DIR, "video_confusion_matrix.csv")
)

pd.DataFrame(
    participant_cm,
    index=list(CLASS_NAMES.values()),
    columns=list(CLASS_NAMES.values())
).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "participant_confusion_matrix.csv"
    )
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n======================================")
print(" VIDEO-LEVEL EVALUATION")
print("======================================")

print("Videos evaluated:", len(video_df))
print("Accuracy:", round(video_metrics["accuracy"], 4))
print("Macro Precision:", round(video_metrics["macro_precision"], 4))
print("Macro Recall:", round(video_metrics["macro_recall"], 4))
print("Macro F1:", round(video_metrics["macro_f1"], 4))

print("\n======================================")
print(" PARTICIPANT-LEVEL EVALUATION")
print("======================================")

print("Participants evaluated:", len(participant_df))
print("Accuracy:", round(participant_metrics["accuracy"], 4))
print("Macro Precision:", round(participant_metrics["macro_precision"], 4))
print("Macro Recall:", round(participant_metrics["macro_recall"], 4))
print("Macro F1:", round(participant_metrics["macro_f1"], 4))

print("\n======================================")
print(" OUTPUT FILES")
print("======================================")

print("Video predictions:", video_output)
print("Participant predictions:", participant_output)
print("Evaluation metrics:", metrics_output)

print("\nBatch evaluation completed successfully.")
