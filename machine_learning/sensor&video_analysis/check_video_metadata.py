
import cv2
import os
import pandas as pd

inventory_path = "outputs/pose_participant_inventory.csv"

df = pd.read_csv(inventory_path)

sample = df.iloc[0]

videos = [
    ("Sequence 01 - Left to Right", sample["sequence_01"]),
    ("Sequence 02 - Right to Left", sample["sequence_02"])
]

results = []

for name, path in videos:

    print("\n================================")
    print(name)
    print("File:", path)

    if not os.path.exists(path):
        print("ERROR: Video file not found")
        continue

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("ERROR: Cannot open video")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    print("FPS:", fps)
    print("Total frames:", frames)
    print("Resolution:", width, "x", height)
    print("Duration:", round(duration, 2), "seconds")

    results.append({
        "video": name,
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": duration
    })

    cap.release()

if results:
    os.makedirs("results/video_metadata", exist_ok=True)

    pd.DataFrame(results).to_csv(
        "results/video_metadata/sample_metadata.csv",
        index=False
    )

    print("\nMetadata saved successfully.")
