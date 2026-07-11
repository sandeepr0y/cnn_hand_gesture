"""
register_gestures.py

Full from-scratch data collection for the redefined 19-gesture MediaPipe
vocabulary (10 base poses + 5 mode-activation gestures + 4 new mouse-only
gestures). Writes directly to config.paths.MERGED_DATASET in the exact
headerless format app/mediapipe/dataset_tools/train_andcompare.py already
expects -- no separate merge_datasets.py step needed for this vocabulary.

Usage
-----
First run (archives any existing hand_gestures_dataset.csv /
mode_gestures_dataset.csv / merged_dataset.csv with a timestamp suffix,
then starts a brand-new empty dataset):

    python app/mediapipe/dataset_tools/register_gestures.py --fresh

Every run after that (resumes from whatever is already in
merged_dataset.csv, so you can stop and continue across sessions):

    python app/mediapipe/dataset_tools/register_gestures.py

Controls
--------
Hold the key for the pose you're making steady in front of the camera to
record samples (500 per gesture, same cap as the rest of the project).
Release the key to stop recording. Press 'q' to quit.

  0-9  base poses          A-E  mode-activation gestures   F,G,H,J  new
                                                             mouse gestures
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.config.paths import (
    HAND_LANDMARK_MODEL,
    HAND_GESTURES_DATASET,
    MODE_GESTURES_DATASET,
    MERGED_DATASET,
)
from app.mediapipe.core.detector import HandDetector
from app.mediapipe.core.feature_engineering import FeatureEngineer

MAX_SAMPLES_PER_GESTURE = 500

# Single source of truth for the new vocabulary: which key registers which
# gesture id, under which name, in which group (group is display-only).
GESTURE_REGISTRY = [
    {"key": "0", "id": 0, "name": "Palm", "group": "Base pose"},
    {"key": "1", "id": 1, "name": "L-Shape", "group": "Base pose"},
    {"key": "2", "id": 2, "name": "Fist", "group": "Base pose"},
    {"key": "3", "id": 3, "name": "Fist Moved", "group": "Base pose"},
    {"key": "4", "id": 4, "name": "Thumb", "group": "Base pose"},
    {"key": "5", "id": 5, "name": "Index", "group": "Base pose"},
    {"key": "6", "id": 6, "name": "OK", "group": "Base pose"},
    {"key": "7", "id": 7, "name": "Palm Moved", "group": "Base pose"},
    {"key": "8", "id": 8, "name": "C-Shape", "group": "Base pose"},
    {"key": "9", "id": 9, "name": "Down", "group": "Base pose"},
    {"key": "A", "id": 10, "name": "Activate Mouse Mode", "group": "Mode activation"},
    {"key": "B", "id": 11, "name": "Activate Drawing Mode", "group": "Mode activation"},
    {"key": "C", "id": 12, "name": "Activate Keyboard Mode", "group": "Mode activation"},
    {"key": "D", "id": 13, "name": "Activate Voice Mode", "group": "Mode activation"},
    {"key": "E", "id": 14, "name": "Exit Mode", "group": "Mode activation"},
    {"key": "F", "id": 15, "name": "Left Click", "group": "New mouse gesture"},
    {"key": "G", "id": 16, "name": "Right Click", "group": "New mouse gesture"},
    {"key": "H", "id": 17, "name": "Double Click", "group": "New mouse gesture"},
    {"key": "J", "id": 18, "name": "Drag Hold", "group": "New mouse gesture"},
]
KEY_TO_GESTURE = {g["key"]: g for g in GESTURE_REGISTRY}


def archive_existing_datasets():
    """Rename any existing dataset CSVs out of the way with a timestamp
    suffix, so a --fresh run can never silently destroy real, previously
    collected data."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for path in (HAND_GESTURES_DATASET, MODE_GESTURES_DATASET, MERGED_DATASET):
        if os.path.exists(path):
            archived = f"{path}.bak-{stamp}"
            os.rename(path, archived)
            print(f"Archived existing dataset: {path} -> {archived}")


def load_existing_counts():
    """Resume per-gesture counts from whatever is already in
    MERGED_DATASET (headerless: 63 features + Gesture_ID per row)."""
    counts = Counter()
    if os.path.exists(MERGED_DATASET):
        with open(MERGED_DATASET, mode="r", newline="") as f:
            for row in csv.reader(f):
                if row:
                    counts[int(float(row[-1]))] += 1
    return counts


def draw_dashboard(frame, counts):
    h, w, _ = frame.shape
    x = w - 300
    y = 30
    cv2.putText(frame, "Registration dashboard:", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y += 22
    last_group = None
    for g in GESTURE_REGISTRY:
        if g["group"] != last_group:
            last_group = g["group"]
            cv2.putText(frame, last_group, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)
            y += 18
        count = counts[g["id"]]
        color = (0, 0, 255) if count >= MAX_SAMPLES_PER_GESTURE else (255, 255, 255)
        cv2.putText(
            frame, f"[{g['key']}] id{g['id']:>2} {g['name']:<20} {count:>3}/{MAX_SAMPLES_PER_GESTURE}",
            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1,
        )
        y += 16


def print_final_summary(counts):
    print("\n" + "=" * 60)
    print(" COLLECTION SUMMARY")
    print("=" * 60)
    incomplete = []
    for g in GESTURE_REGISTRY:
        count = counts[g["id"]]
        status = "FULL" if count >= MAX_SAMPLES_PER_GESTURE else "INCOMPLETE"
        if status == "INCOMPLETE":
            incomplete.append(g)
        print(f"  [{g['key']}] id{g['id']:>2}  {g['name']:<22} {count:>3}/{MAX_SAMPLES_PER_GESTURE}  {status}")
    if incomplete:
        print(f"\n{len(incomplete)} gesture(s) still need more samples: "
              + ", ".join(f"{g['key']} ({g['name']})" for g in incomplete))
        print("Re-run this script (without --fresh) to resume and top them up.")
    else:
        print("\nAll 19 gestures are at the 500-sample cap. Next step:")
        print("  python app/mediapipe/dataset_tools/train_andcompare.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh", action="store_true",
        help="Archive any existing dataset CSVs and start a brand-new empty one.",
    )
    args = parser.parse_args()

    if not os.path.exists(HAND_LANDMARK_MODEL):
        raise FileNotFoundError(f"Missing '{HAND_LANDMARK_MODEL}'.")

    if args.fresh:
        archive_existing_datasets()

    counts = load_existing_counts()

    print("=" * 60)
    print(" GESTURE REGISTRATION -- 19-gesture vocabulary")
    print("=" * 60)
    for g in GESTURE_REGISTRY:
        print(f"  [{g['key']}] id{g['id']:>2}  {g['group']:<18} {g['name']}")
    print("\nHold the key for the pose you're making to record samples. Press 'q' to quit.\n")

    detector = HandDetector()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            detection_result = detector.detect(frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            gesture = KEY_TO_GESTURE.get(chr(key).upper()) if 32 <= key <= 126 else None

            if detector.is_hand_present(detection_result):
                landmarks = detector.get_landmarks(detection_result)
                detector.draw_landmarks(frame, landmarks)

                if gesture is not None:
                    gesture_id = gesture["id"]
                    if counts[gesture_id] < MAX_SAMPLES_PER_GESTURE:
                        features = FeatureEngineer.normalize(landmarks)
                        with open(MERGED_DATASET, mode="a", newline="") as f:
                            csv.writer(f).writerow(list(features) + [gesture_id])
                        counts[gesture_id] += 1
                        status_text = f"SAVING [{gesture['key']}] {gesture['name']}: {counts[gesture_id]}/{MAX_SAMPLES_PER_GESTURE}"
                        cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        status_text = f"[{gesture['key']}] {gesture['name']} already FULL ({MAX_SAMPLES_PER_GESTURE})"
                        cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif gesture is not None:
                cv2.putText(frame, "No hand detected", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            draw_dashboard(frame, counts)
            cv2.imshow("Gesture Registration", frame)
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    print_final_summary(counts)


if __name__ == "__main__":
    main()
