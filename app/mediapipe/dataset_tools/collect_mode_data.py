"""
collect_mode_data.py

Collect high-level interaction mode gestures.

Gesture IDs
-----------
10 : Mouse Mode
11 : Drawing Mode
12 : Keyboard Mode
13 : Voice Mode
14 : Exit Mode
"""

import csv
import os
import sys
from collections import Counter

import cv2
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.config.config import HAND_LANDMARK_MODEL, MODE_GESTURES_DATASET, FRAME_WIDTH, FRAME_HEIGHT
from app.mediapipe.core.feature_engineering import FeatureEngineer
from app.mediapipe.core.detector import HandDetector

# ==========================================================
# CONFIGURATION
# ==========================================================

CSV_FILE_NAME = MODE_GESTURES_DATASET
MAX_SAMPLES_PER_GESTURE = 500

LABELS = {
    ord('m'): 10,
    ord('d'): 11,
    ord('k'): 12,
    ord('v'): 13,
    ord('e'): 14,
}

LABEL_NAMES = {
    10: "Mouse Mode",
    11: "Drawing Mode",
    12: "Keyboard Mode",
    13: "Voice Mode",
    14: "Exit Mode",
}

if not os.path.exists(HAND_LANDMARK_MODEL):
    raise FileNotFoundError(f"{HAND_LANDMARK_MODEL} not found.")

# ==========================================================
# DATASET COUNTS
# ==========================================================

gesture_counts = Counter()

if not os.path.exists(CSV_FILE_NAME):
    headers = []
    for i in range(21):
        headers.extend([f"x{i}", f"y{i}", f"z{i}"])
    headers.append("Gesture_ID")
    with open(CSV_FILE_NAME, mode="w", newline="") as f:
        csv.writer(f).writerow(headers)

with open(CSV_FILE_NAME, mode="r", newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) != 64:
            continue
        if row[-1] == "Gesture_ID":
            continue
        try:
            gesture_counts[int(row[-1])] += 1
        except ValueError:
            continue

# ==========================================================
# MEDIAPIPE / CAMERA
# ==========================================================

detector = HandDetector()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("=" * 60)
print(" AI-HCI MODE DATA COLLECTOR ")
print("=" * 60)
print("Press")
print(" M : Mouse Mode")
print(" D : Drawing Mode")
print(" K : Keyboard Mode")
print(" V : Voice Mode")
print(" E : Exit Mode")
print()
print(" Q : Quit")
print("=" * 60)

current_label = None

# ==========================================================
# MAIN LOOP
# ==========================================================

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        detection_result = detector.detect(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in LABELS:
            current_label = LABELS[key]
            print(f"\nRecording : {LABEL_NAMES[current_label]}")
        elif key == ord('q'):
            break

        if detector.is_hand_present(detection_result):
            hand_landmarks = detector.get_landmarks(detection_result)
            detector.draw_landmarks(frame, hand_landmarks)
            processed_row = FeatureEngineer.normalize(hand_landmarks)

            if current_label is not None:
                current_count = gesture_counts[current_label]

                if current_count < MAX_SAMPLES_PER_GESTURE:
                    full_row = list(processed_row) + [current_label]

                    with open(CSV_FILE_NAME, mode="a", newline="") as f:
                        csv.writer(f).writerow(full_row)

                    gesture_counts[current_label] += 1

                    cv2.putText(frame, f"SAVING : {LABEL_NAMES[current_label]}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(frame, f"{gesture_counts[current_label]}/{MAX_SAMPLES_PER_GESTURE}",
                                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, f"{LABEL_NAMES[current_label]} FULL",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        current_text = "NONE" if current_label is None else LABEL_NAMES[current_label]
        cv2.putText(frame, f"Current Label : {current_text}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        y = 30
        cv2.putText(frame, "Mode Dataset", (920, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 30

        for gesture_id in sorted(LABEL_NAMES.keys()):
            count = gesture_counts[gesture_id]
            color = (0, 0, 255) if count >= MAX_SAMPLES_PER_GESTURE else (255, 255, 255)
            cv2.putText(frame, f"{gesture_id} : {LABEL_NAMES[gesture_id]} ({count}/500)",
                        (900, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            y += 25

        cv2.imshow("Mode Gesture Collector", frame)
finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()

print()
print("=" * 50)
print("Collection Finished.")
print("=" * 50)
