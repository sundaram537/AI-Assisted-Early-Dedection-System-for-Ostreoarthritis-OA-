
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os
import math

# ==========================================
# CONFIGURATION
# ==========================================

INVENTORY_FILE = "outputs/pose_participant_inventory.csv"

# New output folder.
# Existing pilot results will NOT be overwritten.
OUTPUT_DIR = "results/video_gait_full_inventory"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_DURATION_SECONDS = 2.0
VISIBILITY_THRESHOLD = 0.5

# None means process ALL inventory records.
# To select specific IDs later, use: [1, 2, 3]
SELECTED_IDS = None

mp_pose = mp.solutions.pose

PASS_COLUMNS = [
    "left_passes_2s",
    "right_passes_2s",
    "bilateral_passes_2s",
    "any_knee_passes_2s"
]


# ==========================================
# KNEE ANGLE FUNCTION
# ==========================================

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


# ==========================================
# DEFAULT QUALITY VALUES FOR FAILED VIDEOS
# ==========================================

def failed_quality(metadata, reason):

    return {
        **metadata,
        "status": "FAILED",
        "failure_reason": reason,
        "left_passes_2s": False,
        "right_passes_2s": False,
        "bilateral_passes_2s": False,
        "any_knee_passes_2s": False
    }


# ==========================================
# FIND ALL CONTINUOUS VALID INTERVALS
# ==========================================

def find_valid_intervals(valid, fps):

    intervals = []
    start = None

    for i, value in enumerate(valid):

        if value and start is None:
            start = i

        elif not value and start is not None:

            end = i - 1
            count = end - start + 1

            intervals.append({
                "start_index": start,
                "end_index": end,
                "start_frame": start,
                "end_frame": end,
                "frame_count": count,
                "duration_seconds": count / fps
            })

            start = None

    if start is not None:

        end = len(valid) - 1
        count = end - start + 1

        intervals.append({
            "start_index": start,
            "end_index": end,
            "start_frame": start,
            "end_frame": end,
            "frame_count": count,
            "duration_seconds": count / fps
        })

    return intervals


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def calculate_features(values, prefix):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {}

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


# ==========================================
# GET LONGEST INTERVAL
# ==========================================

def get_longest_interval(intervals):

    if not intervals:
        return None

    return max(
        intervals,
        key=lambda x: x["frame_count"]
    )


# ==========================================
# PROCESS ONE VIDEO
# ==========================================

def process_video(
    path,
    participant_id,
    category,
    severity,
    sequence
):

    metadata = {
        "participant_id": participant_id,
        "category": category,
        "severity": severity,
        "sequence": sequence,
        "video_path": path
    }

    if not os.path.isfile(path):

        quality = failed_quality(
            metadata,
            "Video file not found"
        )

        return None, None, None, quality

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():

        quality = failed_quality(
            metadata,
            "Could not open video"
        )

        return None, None, None, quality

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 50.0

    left_angles = []
    right_angles = []

    left_visibility = []
    right_visibility = []

    frame_indices = []

    processing_error = None

    try:

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:

            frame_index = 0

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

                left_vis = np.nan
                right_vis = np.nan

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

                        minimum_visibility = min(
                            visibility
                        )

                        if (
                            minimum_visibility
                            < VISIBILITY_THRESHOLD
                        ):
                            return np.nan, minimum_visibility

                        coords = [
                            (
                                point.x * width,
                                point.y * height
                            )
                            for point in points
                        ]

                        angle = calculate_angle(
                            coords[0],
                            coords[1],
                            coords[2]
                        )

                        return angle, minimum_visibility

                    # Left hip, knee, ankle
                    left_angle, left_vis = (
                        get_knee_angle([23, 25, 27])
                    )

                    # Right hip, knee, ankle
                    right_angle, right_vis = (
                        get_knee_angle([24, 26, 28])
                    )

                left_angles.append(left_angle)
                right_angles.append(right_angle)

                left_visibility.append(left_vis)
                right_visibility.append(right_vis)

                frame_indices.append(frame_index)

                frame_index += 1

    except Exception as e:

        processing_error = str(e)

    finally:

        cap.release()

    if processing_error is not None:

        quality = failed_quality(
            metadata,
            processing_error
        )

        return None, None, None, quality

    if len(left_angles) == 0:

        quality = failed_quality(
            metadata,
            "No frames processed"
        )

        return None, None, None, quality

    left_angles = np.asarray(
        left_angles, dtype=float
    )

    right_angles = np.asarray(
        right_angles, dtype=float
    )

    left_visibility = np.asarray(
        left_visibility, dtype=float
    )

    right_visibility = np.asarray(
        right_visibility, dtype=float
    )

    left_valid = np.isfinite(left_angles)
    right_valid = np.isfinite(right_angles)

    bilateral_valid = (
        left_valid & right_valid
    )

    # ======================================
    # TIME-BASED MINIMUM FRAME REQUIREMENT
    # ======================================

    minimum_frames = int(
        math.ceil(
            fps * MIN_DURATION_SECONDS - 1e-9
        )
    )

    # ======================================
    # FIND INDEPENDENT INTERVALS
    # ======================================

    left_intervals = find_valid_intervals(
        left_valid, fps
    )

    right_intervals = find_valid_intervals(
        right_valid, fps
    )

    bilateral_intervals = find_valid_intervals(
        bilateral_valid, fps
    )

    left_longest = get_longest_interval(
        left_intervals
    )

    right_longest = get_longest_interval(
        right_intervals
    )

    bilateral_longest = get_longest_interval(
        bilateral_intervals
    )

    # ======================================
    # FRAME-LEVEL DATA
    # ======================================

    frame_df = pd.DataFrame({

        **{
            key: [value] * len(frame_indices)
            for key, value in metadata.items()
        },

        "fps": fps,

        "frame": frame_indices,

        "time_seconds": (
            np.asarray(frame_indices) / fps
        ),

        "left_knee_angle": left_angles,

        "right_knee_angle": right_angles,

        "left_visibility": left_visibility,

        "right_visibility": right_visibility,

        "left_valid": left_valid,

        "right_valid": right_valid,

        "bilateral_valid": bilateral_valid
    })

    # ======================================
    # QUALITY REPORT
    # ======================================

    quality = {
        **metadata,

        "status": "PROCESSED",

        "failure_reason": "",

        "fps": fps,

        "total_frames": len(frame_indices),

        "minimum_frames_required": minimum_frames,

        "left_valid_frames": int(left_valid.sum()),

        "right_valid_frames": int(right_valid.sum()),

        "both_valid_frames": int(
            bilateral_valid.sum()
        ),

        "left_interval_count": len(left_intervals),

        "right_interval_count": len(right_intervals),

        "bilateral_interval_count": len(
            bilateral_intervals
        )
    }

    # ======================================
    # INTERVAL QUALITY
    # ======================================

    for name, interval in [
        ("left", left_longest),
        ("right", right_longest),
        ("bilateral", bilateral_longest)
    ]:

        if interval is None:

            quality[name + "_longest_frames"] = 0
            quality[name + "_longest_seconds"] = 0
            quality[name + "_start_frame"] = np.nan
            quality[name + "_end_frame"] = np.nan
            quality[name + "_passes_2s"] = False

        else:

            quality[name + "_longest_frames"] = (
                interval["frame_count"]
            )

            quality[name + "_longest_seconds"] = (
                interval["duration_seconds"]
            )

            quality[name + "_start_frame"] = (
                interval["start_frame"]
            )

            quality[name + "_end_frame"] = (
                interval["end_frame"]
            )

            quality[name + "_passes_2s"] = (
                interval["frame_count"] >= minimum_frames
            )

    # Explicitly add all four pass indicators.
    quality["left_passes_2s"] = bool(
        quality["left_passes_2s"]
    )

    quality["right_passes_2s"] = bool(
        quality["right_passes_2s"]
    )

    quality["bilateral_passes_2s"] = bool(
        quality["bilateral_passes_2s"]
    )

    quality["any_knee_passes_2s"] = (
        quality["left_passes_2s"]
        or quality["right_passes_2s"]
    )

    # ======================================
    # SAVE ALL INTERVAL DETAILS
    # ======================================

    interval_rows = []

    for name, intervals in [
        ("LEFT", left_intervals),
        ("RIGHT", right_intervals),
        ("BILATERAL", bilateral_intervals)
    ]:

        for number, interval in enumerate(
            intervals, start=1
        ):

            interval_rows.append({

                **metadata,

                "knee": name,

                "interval_number": number,

                "start_frame": interval["start_frame"],

                "end_frame": interval["end_frame"],

                "frame_count": interval["frame_count"],

                "duration_seconds": (
                    interval["duration_seconds"]
                ),

                "passes_2s": (
                    interval["frame_count"]
                    >= minimum_frames
                )
            })

    interval_df = pd.DataFrame(interval_rows)

    # ======================================
    # INDEPENDENT KNEE FEATURES
    # ======================================

    feature_row = {
        **metadata,

        "fps": fps,

        "total_frames": len(frame_indices),

        "minimum_frames_required": minimum_frames
    }

    # Left knee uses its own longest valid interval.
    if (
        left_longest is not None
        and left_longest["frame_count"] >= minimum_frames
    ):

        start = left_longest["start_index"]
        end = left_longest["end_index"]

        left_segment = left_angles[start:end + 1]

        feature_row.update(
            calculate_features(
                left_segment,
                "left_independent"
            )
        )

    # Right knee uses its own longest valid interval.
    if (
        right_longest is not None
        and right_longest["frame_count"] >= minimum_frames
    ):

        start = right_longest["start_index"]
        end = right_longest["end_index"]

        right_segment = right_angles[start:end + 1]

        feature_row.update(
            calculate_features(
                right_segment,
                "right_independent"
            )
        )

    # ======================================
    # BILATERAL FEATURES
    # ======================================

    if (
        bilateral_longest is not None
        and bilateral_longest["frame_count"] >= minimum_frames
    ):

        start = bilateral_longest["start_index"]
        end = bilateral_longest["end_index"]

        left_bilateral = left_angles[start:end + 1]
        right_bilateral = right_angles[start:end + 1]

        feature_row.update(
            calculate_features(
                left_bilateral,
                "left_bilateral"
            )
        )

        feature_row.update(
            calculate_features(
                right_bilateral,
                "right_bilateral"
            )
        )

        feature_row[
            "left_right_mean_difference"
        ] = abs(
            np.mean(left_bilateral)
            - np.mean(right_bilateral)
        )

        feature_row[
            "left_right_std_difference"
        ] = abs(
            np.std(left_bilateral)
            - np.std(right_bilateral)
        )

    # ======================================
    # FEATURE QUALITY FLAGS
    # ======================================

    feature_row["left_passes_2s"] = (
        quality["left_passes_2s"]
    )

    feature_row["right_passes_2s"] = (
        quality["right_passes_2s"]
    )

    feature_row["bilateral_passes_2s"] = (
        quality["bilateral_passes_2s"]
    )

    feature_row["any_knee_passes_2s"] = (
        quality["any_knee_passes_2s"]
    )

    return (
        frame_df,
        feature_row,
        interval_df,
        quality
    )


# ==========================================
# MAIN PROGRAM
# ==========================================

print(
    "\n========== FULL INVENTORY KNEE EXTRACTION =========="
)

print("Reading inventory...")

inventory = pd.read_csv(INVENTORY_FILE)

required_columns = [
    "participant_id",
    "category",
    "severity",
    "sequence_01",
    "sequence_02"
]

missing_columns = [
    col for col in required_columns
    if col not in inventory.columns
]

if missing_columns:
    raise ValueError(
        "Missing inventory columns: "
        + str(missing_columns)
    )

inventory["participant_id"] = pd.to_numeric(
    inventory["participant_id"],
    errors="coerce"
)

inventory = inventory.dropna(
    subset=["participant_id"]
).copy()

inventory["participant_id"] = (
    inventory["participant_id"].astype(int)
)

# ==========================================
# SELECT FULL INVENTORY OR SPECIFIC IDS
# ==========================================

if SELECTED_IDS is None:

    selected = inventory.copy()

else:

    selected = inventory[
        inventory["participant_id"].isin(
            SELECTED_IDS
        )
    ].copy()

print(
    "\nSelected inventory records:",
    len(selected)
)

print("\nSelected category counts:")

print(
    selected.groupby(
        ["category", "severity"]
    ).size().to_string()
)

print(
    "\nVideos expected:",
    len(selected) * 2
)

if len(selected) == 0:
    raise ValueError(
        "No inventory records selected. "
        "Check the inventory and selection settings."
    )

# ==========================================
# PROCESS ALL SELECTED RECORDS
# ==========================================

frame_rows = []
feature_rows = []
interval_rows = []
quality_rows = []

for record_number, (_, record) in enumerate(
    selected.iterrows(), start=1
):

    participant_id = int(
        record["participant_id"]
    )

    category = record["category"]

    severity = record["severity"]

    print(
        f"\nRecord {record_number}/{len(selected)}"
        f" | ID {participant_id}"
        f" | {category}"
        f" | {severity}"
    )

    for sequence_col, sequence_name in [
        ("sequence_01", "Left_to_Right"),
        ("sequence_02", "Right_to_Left")
    ]:

        path = record[sequence_col]

        if pd.isna(path) or not str(path).strip():

            metadata = {
                "participant_id": participant_id,
                "category": category,
                "severity": severity,
                "sequence": sequence_name,
                "video_path": ""
            }

            quality_rows.append(
                failed_quality(
                    metadata,
                    "Missing inventory path"
                )
            )

            print(
                sequence_name,
                "| FAILED: Missing inventory path"
            )

            continue

        (
            frame_df,
            feature,
            interval_df,
            quality
        ) = process_video(
            str(path),
            participant_id,
            category,
            severity,
            sequence_name
        )

        quality_rows.append(quality)

        if frame_df is not None:
            frame_rows.append(frame_df)

        if feature is not None:
            feature_rows.append(feature)

        if (
            interval_df is not None
            and len(interval_df) > 0
        ):
            interval_rows.append(interval_df)

        print(
            sequence_name,
            "| Status:",
            quality.get("status"),
            "| Left:",
            quality.get("left_passes_2s", False),
            "| Right:",
            quality.get("right_passes_2s", False),
            "| Bilateral:",
            quality.get("bilateral_passes_2s", False),
            "| Any knee:",
            quality.get("any_knee_passes_2s", False)
        )


# ==========================================
# COMBINE RESULTS
# ==========================================

print("\nCombining extracted results...")

frames_df = (
    pd.concat(frame_rows, ignore_index=True)
    if frame_rows else pd.DataFrame()
)

features_df = pd.DataFrame(feature_rows)

intervals_df = (
    pd.concat(interval_rows, ignore_index=True)
    if interval_rows else pd.DataFrame()
)

quality_df = pd.DataFrame(quality_rows)

# Ensure quality flags exist, including for failed videos.
for column in PASS_COLUMNS:

    if column not in quality_df.columns:
        quality_df[column] = False

    quality_df[column] = (
        quality_df[column]
        .fillna(False)
        .astype(bool)
    )

# ==========================================
# BILATERAL DATASET
# ==========================================

if len(features_df):

    bilateral_features_df = features_df[
        features_df["bilateral_passes_2s"] == True
    ].copy()

else:

    bilateral_features_df = pd.DataFrame()


# ==========================================
# SAVE OUTPUT FILES
# ==========================================

outputs = {

    "frame_level_angles.csv": frames_df,

    "independent_gait_features.csv": features_df,

    "bilateral_gait_features.csv": bilateral_features_df,

    "independent_quality_report.csv": quality_df,

    "interval_details.csv": intervals_df
}

print("\nSaving output files...")

for filename, dataframe in outputs.items():

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    print(
        "Saved:",
        output_path,
        "| Rows:",
        len(dataframe)
    )


# ==========================================
# FINAL SUMMARY
# ==========================================

print(
    "\n========== FULL INVENTORY EXTRACTION SUMMARY =========="
)

print("Inventory records:", len(selected))

print("Expected videos:", len(selected) * 2)

print("Videos checked:", len(quality_df))

print(
    "Successfully processed videos:",
    int((quality_df["status"] == "PROCESSED").sum())
)

print(
    "Failed videos:",
    int((quality_df["status"] == "FAILED").sum())
)

print("Frame-level rows:", len(frames_df))

print("Feature rows:", len(features_df))

print(
    "Bilateral feature rows:",
    len(bilateral_features_df)
)

print("\nCLASS COUNTS IN SELECTED INVENTORY")

print(
    selected.groupby(
        ["category", "severity"]
    ).size().to_string()
)

# ==========================================
# PASS RATE SUMMARIES
# ==========================================

if len(quality_df):

    for column, heading in [
        ("left_passes_2s", "LEFT KNEE"),
        ("right_passes_2s", "RIGHT KNEE"),
        ("bilateral_passes_2s", "BILATERAL"),
        ("any_knee_passes_2s", "ANY KNEE")
    ]:

        print(
            f"\n{heading} PASS RATE BY CLASS"
        )

        print(
            quality_df.groupby(
                ["category", "severity"]
            )[column].agg(
                ["sum", "count", "mean"]
            ).to_string()
        )

# ==========================================
# SEQUENCE-LEVEL SUMMARY
# ==========================================

if len(quality_df):

    print("\nPASS RATE BY WALKING DIRECTION")

    print(
        quality_df.groupby(
            "sequence"
        )[PASS_COLUMNS].mean().to_string()
    )

# ==========================================
# FINAL OUTPUT LOCATION
# ==========================================

print("\nOutput directory:", OUTPUT_DIR)

print(
    "\nFull inventory independent extraction completed."
)
