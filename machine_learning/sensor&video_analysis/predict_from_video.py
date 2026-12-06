
import os
import sys
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "models/best_model.pkl"

SAMPLED_FRAMES = 5

FEATURE_COLUMNS = [
    "detection_rate",
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",
    "hip_visibility_difference",
    "knee_visibility_difference",
    "ankle_visibility_difference"
]

LABEL_MAPPING = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
}

LANDMARKS = {
    "left_hip_visibility": 23,
    "right_hip_visibility": 24,
    "left_knee_visibility": 25,
    "right_knee_visibility": 26,
    "left_ankle_visibility": 27,
    "right_ankle_visibility": 28
}


# =====================================================
# EXTRACT FEATURES FROM VIDEO
# =====================================================

def extract_video_features(video_path):

    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        min(SAMPLED_FRAMES, total_frames),
        dtype=int
    )

    visibility_scores = {
        name: [] for name in LANDMARKS
    }

    detected_frames = 0

    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        min_detection_confidence=0.5
    )

    try:

        for frame_index in frame_indices:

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

                detected_frames += 1

                for name, landmark_index in LANDMARKS.items():

                    visibility = (
                        result.pose_landmarks
                        .landmark[landmark_index]
                        .visibility
                    )

                    visibility_scores[name].append(
                        float(visibility)
                    )

    finally:

        pose.close()
        cap.release()

    if detected_frames == 0:
        raise ValueError(
            "No person detected in sampled frames. "
            "Try a clearer, full-body walking video."
        )

    # Calculate average visibility per joint.
    averages = {}

    for name, scores in visibility_scores.items():

        averages[name] = (
            float(np.mean(scores))
            if scores else 0.0
        )

    # Calculate detection rate.
    detection_rate = (
        detected_frames / len(frame_indices)
    )

    # Calculate left-right visibility differences.
    hip_difference = abs(
        averages["left_hip_visibility"]
        - averages["right_hip_visibility"]
    )

    knee_difference = abs(
        averages["left_knee_visibility"]
        - averages["right_knee_visibility"]
    )

    ankle_difference = abs(
        averages["left_ankle_visibility"]
        - averages["right_ankle_visibility"]
    )

    features = {
        "detection_rate": detection_rate,
        **averages,
        "hip_visibility_difference": hip_difference,
        "knee_visibility_difference": knee_difference,
        "ankle_visibility_difference": ankle_difference
    }

    return features, detected_frames, len(frame_indices)


# =====================================================
# PREDICT USING TRAINED MODEL
# =====================================================

def predict_person(video_path):

    print("\n========== VIDEO-BASED MODEL TEST ==========")

    print("\nVideo:", video_path)

    # Extract features.
    features, detected, sampled = extract_video_features(
        video_path
    )

    print("\nPose detection completed.")
    print("Frames sampled:", sampled)
    print("Frames detected:", detected)

    # Arrange features in exact training order.
    input_df = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    print("\nExtracted model features:")
    print(input_df.to_string(index=False))

    # Load trained model.
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    # Verify feature compatibility when available.
    expected = getattr(
        model,
        "feature_names_in_",
        None
    )

    if expected is not None:
        if list(expected) != FEATURE_COLUMNS:
            raise ValueError(
                "Feature order does not match trained model."
            )

    # Predict category.
    prediction = model.predict(input_df)[0]

    predicted_label = LABEL_MAPPING.get(
        int(prediction),
        "Unknown"
    )

    print("\n========== PREDICTION RESULT ==========")

    print("Predicted category:", predicted_label)

    # Display model probabilities.
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            input_df
        )[0]

        print("\nModel probability scores:")

        for class_id, probability in zip(
            model.classes_,
            probabilities
        ):

            label = LABEL_MAPPING.get(
                int(class_id),
                "Unknown"
            )

            print(
                f"{label}: {probability * 100:.2f}%"
            )

    print("\n=======================================")

    print(
        "Experimental classification only. "
        "This is not a clinical OA diagnosis."
    )


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "\nUsage:\n"
            "python predict_from_video.py "
            "\"path_to_walking_video\""
        )

        sys.exit(1)

    video_path = sys.argv[1]

    try:

        predict_person(video_path)

    except Exception as error:

        print("\nERROR:", error)
        sys.exit(1)
