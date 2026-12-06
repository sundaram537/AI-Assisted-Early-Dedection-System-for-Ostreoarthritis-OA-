
import os
import sys
import math
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "models/final_video_gait_bilateral_svm.pkl"

FEATURE_PATH = "models/final_video_gait_feature_columns.pkl"

MIN_DURATION_SECONDS = 2.0
VISIBILITY_THRESHOLD = 0.5

mp_pose = mp.solutions.pose

# =====================================================
# EXACT TRAINING FEATURE ORDER
# =====================================================

FEATURE_COLUMNS = [
    "left_bilateral_mean",
    "left_bilateral_median",
    "left_bilateral_std",
    "left_bilateral_min",
    "left_bilateral_max",
    "left_bilateral_p05",
    "left_bilateral_p95",
    "left_bilateral_robust_range",
    "left_bilateral_mean_abs_change",
    "left_bilateral_change_std",

    "right_bilateral_mean",
    "right_bilateral_median",
    "right_bilateral_std",
    "right_bilateral_min",
    "right_bilateral_max",
    "right_bilateral_p05",
    "right_bilateral_p95",
    "right_bilateral_robust_range",
    "right_bilateral_mean_abs_change",
    "right_bilateral_change_std",

    "left_right_mean_difference",
    "left_right_std_difference"
]

# =====================================================
# KNEE ANGLE CALCULATION
# =====================================================

def calculate_angle(a, b, c):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    if denominator == 0:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


# =====================================================
# FEATURE CALCULATION
# =====================================================

def calculate_features(values, prefix):

    values = np.asarray(values, dtype=float)

    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(
            f"Invalid values in {prefix} knee features."
        )

    changes = np.diff(values)

    return {
        prefix + "_mean": np.mean(values),
        prefix + "_median": np.median(values),
        prefix + "_std": np.std(values),
        prefix + "_min": np.min(values),
        prefix + "_max": np.max(values),
        prefix + "_p05": np.percentile(values, 5),
        prefix + "_p95": np.percentile(values, 95),

        prefix + "_robust_range": (
            np.percentile(values, 95)
            - np.percentile(values, 5)
        ),

        prefix + "_mean_abs_change": (
            np.mean(np.abs(changes))
            if len(changes) else np.nan
        ),

        prefix + "_change_std": (
            np.std(changes)
            if len(changes) else np.nan
        )
    }


# =====================================================
# EXTRACT BILATERAL GAIT FEATURES FROM VIDEO
# =====================================================

def extract_gait_features(video_path):

    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(
            "Unable to open video file."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(
            "Video FPS could not be determined."
        )

    left_angles = []
    right_angles = []

    frame_count = 0

    print("\nProcessing walking video...")
    print("FPS:", fps)

    try:

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                output = pose.process(rgb)

                left_angle = np.nan
                right_angle = np.nan

                if output.pose_landmarks:

                    landmarks = (
                        output.pose_landmarks.landmark
                    )

                    def get_knee_angle(ids):

                        points = [
                            landmarks[i] for i in ids
                        ]

                        visibility = [
                            point.visibility
                            for point in points
                        ]

                        if min(visibility) < VISIBILITY_THRESHOLD:
                            return np.nan

                        coordinates = [
                            (
                                point.x * width,
                                point.y * height
                            )
                            for point in points
                        ]

                        return calculate_angle(
                            coordinates[0],
                            coordinates[1],
                            coordinates[2]
                        )

                    left_angle = get_knee_angle(
                        [23, 25, 27]
                    )

                    right_angle = get_knee_angle(
                        [24, 26, 28]
                    )

                left_angles.append(left_angle)
                right_angles.append(right_angle)

                frame_count += 1

    finally:
        cap.release()

    if frame_count == 0:
        raise ValueError(
            "No readable frames were found."
        )

    left_angles = np.asarray(
        left_angles,
        dtype=float
    )

    right_angles = np.asarray(
        right_angles,
        dtype=float
    )

    # =============================================
    # FIND CONTINUOUS BILATERAL VALID INTERVALS
    # =============================================

    bilateral_valid = (
        np.isfinite(left_angles)
        & np.isfinite(right_angles)
    )

    minimum_frames = int(
        math.ceil(
            fps * MIN_DURATION_SECONDS - 1e-9
        )
    )

    intervals = []
    start = None

    for i, valid in enumerate(bilateral_valid):

        if valid and start is None:
            start = i

        elif not valid and start is not None:

            end = i - 1

            intervals.append(
                (start, end)
            )

            start = None

    if start is not None:
        intervals.append(
            (start, len(bilateral_valid) - 1)
        )

    if not intervals:
        raise ValueError(
            "No continuous bilateral valid interval found. "
            "Both knees must be visible."
        )

    # Select longest continuous interval
    start, end = max(
        intervals,
        key=lambda x: x[1] - x[0] + 1
    )

    valid_frames = end - start + 1

    duration = valid_frames / fps

    print("\nVideo extraction summary")
    print("------------------------")
    print("Total frames:", frame_count)
    print("Bilateral valid intervals:", len(intervals))
    print("Selected interval start:", start)
    print("Selected interval end:", end)
    print("Selected valid frames:", valid_frames)
    print("Minimum required frames:", minimum_frames)
    print("Selected interval duration:", round(duration, 3), "seconds")

    if valid_frames < minimum_frames:
        raise ValueError(
            "The longest bilateral valid interval is shorter "
            "than 2 seconds. This video cannot be classified."
        )

    # =============================================
    # EXTRACT THE SELECTED BILATERAL SEGMENT
    # =============================================

    left_segment = left_angles[start:end + 1]
    right_segment = right_angles[start:end + 1]

    if not (
        np.isfinite(left_segment).all()
        and np.isfinite(right_segment).all()
    ):
        raise ValueError(
            "Invalid angle values in selected interval."
        )

    features = {}

    features.update(
        calculate_features(
            left_segment,
            "left_bilateral"
        )
    )

    features.update(
        calculate_features(
            right_segment,
            "right_bilateral"
        )
    )

    features["left_right_mean_difference"] = abs(
        np.mean(left_segment)
        - np.mean(right_segment)
    )

    features["left_right_std_difference"] = abs(
        np.std(left_segment)
        - np.std(right_segment)
    )

    return features, {
        "fps": fps,
        "total_frames": frame_count,
        "valid_frames": valid_frames,
        "duration": duration
    }


# =====================================================
# LOAD MODEL AND PREDICT
# =====================================================

def predict_video(video_path):

    print("\n" + "=" * 65)
    print("VISION MODEL 2 - BILATERAL GAIT VIDEO TEST")
    print("=" * 65)

    print("\nInput video:", video_path)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Final gait model not found: " + MODEL_PATH
        )

    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(
            "Feature metadata not found: " + FEATURE_PATH
        )

    model = joblib.load(MODEL_PATH)

    expected_features = joblib.load(
        FEATURE_PATH
    )

    if list(expected_features) != FEATURE_COLUMNS:
        raise ValueError(
            "Feature metadata does not match prediction script."
        )

    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError(
            "Model feature order does not match."
        )

    # Extract features
    features, quality = extract_gait_features(
        video_path
    )

    # Arrange in exact training order
    input_df = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    print("\nExtracted 22 bilateral features:")
    print(input_df.to_string(index=False))

    # Prediction
    prediction = model.predict(input_df)[0]

    print("\n" + "=" * 65)
    print("EXPERIMENTAL PREDICTION RESULT")
    print("=" * 65)

    print("\nPredicted category:", prediction)

    # Display model scores
    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(input_df)[0]

        print("\nModel class scores:")

        for label, score in zip(
            model.classes_,
            scores
        ):

            print(
                f"{label}: {score * 100:.2f}%"
            )

    print("\nVideo quality:")
    print("FPS:", quality["fps"])
    print("Total frames:", quality["total_frames"])
    print("Valid bilateral frames:", quality["valid_frames"])
    print("Valid interval:", quality["duration"], "seconds")

    print("\n" + "=" * 65)
    print("IMPORTANT LIMITATIONS")
    print("=" * 65)

    print(
        "This is an experimental classification, "
        "not a clinical OA diagnosis."
    )

    print(
        "Displayed class scores are not calibrated "
        "clinical probabilities or individual risk percentages."
    )

    print(
        "Recording FPS, camera position, walking direction "
        "and duration can affect the result."
    )

    print(
        "The research dataset contains recording-condition "
        "differences between classes. Interpret this result "
        "with particular caution."
    )

    print("\nVideo test completed.")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "\nUsage:\n"
            'python predict_from_gait_video.py "video_path"'
        )

        sys.exit(1)

    try:

        predict_video(sys.argv[1])

    except Exception as error:

        print("\nPREDICTION FAILED")
        print("Reason:", error)

        sys.exit(1)
