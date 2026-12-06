
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# ==========================================
# CONFIGURATION
# ==========================================

INVENTORY = "outputs/pose_participant_inventory.csv"
OUTPUT_DIR = "results/gait_feature_pilot"

VISIBILITY_THRESHOLD = 0.50

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# KNEE ANGLE CALCULATION
# ==========================================

def calculate_angle(hip, knee, ankle):
    """
    Calculate the 2D angle at the knee.
    A relatively straight leg approaches 180 degrees.
    """

    vector1 = np.array(hip) - np.array(knee)
    vector2 = np.array(ankle) - np.array(knee)

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    if norm1 == 0 or norm2 == 0:
        return np.nan

    cosine = np.dot(vector1, vector2) / (norm1 * norm2)
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle


# ==========================================
# PROCESS ONE VIDEO
# ==========================================

def process_video(video_path, sequence_name, pose):

    print("\nProcessing:", sequence_name)
    print("File:", video_path)

    if not os.path.exists(video_path):
        print("ERROR: Video not found.")
        return []

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Cannot open video.")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_number = 0
    records = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        left_angle = np.nan
        right_angle = np.nan

        left_visibility = np.nan
        right_visibility = np.nan

        if result.pose_landmarks:

            landmarks = result.pose_landmarks.landmark

            # Left hip, knee and ankle
            left_ids = [23, 25, 27]

            # Right hip, knee and ankle
            right_ids = [24, 26, 28]

            def extract_side(ids):

                points = []
                visibility = []

                for landmark_id in ids:

                    landmark = landmarks[landmark_id]

                    points.append([
                        landmark.x * width,
                        landmark.y * height
                    ])

                    visibility.append(landmark.visibility)

                if min(visibility) < VISIBILITY_THRESHOLD:
                    return np.nan, min(visibility)

                angle = calculate_angle(
                    points[0],
                    points[1],
                    points[2]
                )

                return angle, min(visibility)

            left_angle, left_visibility = extract_side(left_ids)

            right_angle, right_visibility = extract_side(right_ids)

        records.append({
            "sequence": sequence_name,
            "frame": frame_number,
            "time_seconds": frame_number / fps if fps > 0 else np.nan,
            "left_knee_angle": left_angle,
            "right_knee_angle": right_angle,
            "left_visibility": left_visibility,
            "right_visibility": right_visibility
        })

        frame_number += 1

        if frame_number % 100 == 0:
            print("Processed frames:", frame_number)

    cap.release()

    print("Total processed frames:", frame_number)

    return records


# ==========================================
# MAIN
# ==========================================

def main():

    inventory = pd.read_csv(INVENTORY)

    # First participant for this pilot test
    participant = inventory.iloc[0]

    participant_id = participant["participant_id"]

    print("\n===================================")
    print("PARTICIPANT:", participant_id)
    print("CATEGORY:", participant["category"])
    print("SEVERITY:", participant["severity"])
    print("===================================")

    videos = [
        ("Sequence_01_Left_to_Right", participant["sequence_01"]),
        ("Sequence_02_Right_to_Left", participant["sequence_02"])
    ]

    mp_pose = mp.solutions.pose

    all_records = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        for sequence_name, video_path in videos:

            records = process_video(
                video_path,
                sequence_name,
                pose
            )

            all_records.extend(records)

    if not all_records:
        print("\nNo frames were processed.")
        return

    frame_df = pd.DataFrame(all_records)

    frame_path = os.path.join(
        OUTPUT_DIR,
        "participant_001_frame_angles.csv"
    )

    frame_df.to_csv(frame_path, index=False)

    # ======================================
    # SUMMARY STATISTICS
    # ======================================

    summary = []

    for sequence in frame_df["sequence"].unique():

        subset = frame_df[
            frame_df["sequence"] == sequence
        ]

        for side in ["left", "right"]:

            column = side + "_knee_angle"

            values = subset[column].dropna()

            if len(values) > 0:

                p05 = values.quantile(0.05)
                p95 = values.quantile(0.95)

                summary.append({
                    "sequence": sequence,
                    "side": side,
                    "total_frames": len(subset),
                    "valid_frames": len(values),
                    "valid_percentage": round(
                        len(values) / len(subset) * 100, 2
                    ),
                    "mean_angle": values.mean(),
                    "median_angle": values.median(),
                    "std_angle": values.std(),
                    "minimum_angle": values.min(),
                    "maximum_angle": values.max(),
                    "p05_angle": p05,
                    "p95_angle": p95,
                    "robust_angle_range": p95 - p05
                })

            else:

                summary.append({
                    "sequence": sequence,
                    "side": side,
                    "total_frames": len(subset),
                    "valid_frames": 0,
                    "valid_percentage": 0
                })

    summary_df = pd.DataFrame(summary)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "participant_001_knee_angle_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\n===================================")
    print("KNEE ANGLE SUMMARY")
    print("===================================")

    print(summary_df.round(2).to_string(index=False))

    print("\nFrame-level output:", frame_path)
    print("Summary output:", summary_path)

    print("\nKnee-angle extraction completed.")


if __name__ == "__main__":
    main()
