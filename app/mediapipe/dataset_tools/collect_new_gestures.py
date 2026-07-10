"""
collect_new_gestures.py

Collect fresh training samples for exactly the three Mouse-click gestures
that need a new physical pose right now, without touching any other
gesture's existing data:

    key 'a' -> Gesture_ID 4  (Mouse: LEFT_CLICK,   pose: Fist-Moved)
    key 'b' -> Gesture_ID 5  (Mouse: RIGHT_CLICK,  pose: Thumb)
    key 'c' -> Gesture_ID 9  (Mouse: DOUBLE_CLICK, pose: C-Shape)

(Gesture_ID 14 / EXIT_MODE already has good data from an earlier run of
this script and is not touched here.)

On startup this script removes any existing rows for exactly these three
Gesture_IDs from hand_gestures_dataset.csv -- every other gesture id's
data (0,1,2,3,6,7,8 and 10,11,12,13,14) is left untouched. This automates
the "data hygiene" step from GESTURE_GUIDE.txt for just these three ids.

Usage
-----
Run this file directly (`python dataset_tools/collect_new_gestures.py`),
hold each new pose steady in front of the camera, and hold down its key to
record ~500 samples. Press 'q' to quit. Afterwards, run (in order):
merge_datasets.py, then dataset_tools/train_andcompare.py, then
dataset_tools/realtime_test.py to verify -- see GESTURE_GUIDE.txt.

Note: all executable logic lives inside main()/`if __name__ == "__main__"`
-- importing this module (e.g. to reuse _strip_gesture_ids in a test) is
side-effect-free and will NOT touch any dataset file or open the camera.
"""

import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

# ==========================================================
# CONFIGURATION -- the four gestures this script (re)collects
# ==========================================================

MAX_SAMPLES_PER_GESTURE = 500


def _strip_gesture_ids(csv_path, gesture_ids):
    """
    Remove rows whose Gesture_ID is in `gesture_ids` from csv_path,
    leaving every other row (and the header, if present) untouched.
    Returns the number of rows removed. Pure file I/O, no side effects
    beyond the given path -- safe to import and unit-test.
    """
    if not os.path.exists(csv_path):
        return 0

    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return 0

    has_header = bool(rows[0]) and rows[0][-1] == "Gesture_ID"
    header = rows[0] if has_header else None
    data_rows = rows[1:] if has_header else rows

    target_strs = {str(g) for g in gesture_ids}
    kept = [r for r in data_rows if not (r and r[-1] in target_strs)]
    removed = len(data_rows) - len(kept)

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(kept)

    return removed


def main():
    import cv2

    from app.mediapipe.config.config import HAND_LANDMARK_MODEL, HAND_GESTURES_DATASET
    from app.mediapipe.core.camera import Camera
    from app.mediapipe.core.detector import HandDetector
    from app.mediapipe.core.feature_engineering import FeatureEngineer

    targets = {
        ord('a'): {"id": 4, "file": HAND_GESTURES_DATASET, "name": "Left Click (Fist-Moved)"},
        ord('b'): {"id": 5, "file": HAND_GESTURES_DATASET, "name": "Right Click (Thumb)"},
        ord('c'): {"id": 9, "file": HAND_GESTURES_DATASET, "name": "Double Click (C-Shape)"},
    }
    id_to_name = {t["id"]: t["name"] for t in targets.values()}

    if not os.path.exists(HAND_LANDMARK_MODEL):
        raise FileNotFoundError(f"{HAND_LANDMARK_MODEL} not found.")

    # STEP 1: strip old rows for exactly these three ids
    print("=" * 60)
    print(" CLEARING OLD DATA FOR IDS 4, 5, 9")
    print("=" * 60)
    removed_hand = _strip_gesture_ids(HAND_GESTURES_DATASET, [4, 5, 9])
    print(f"Removed {removed_hand} old rows for ids 4/5/9 from {HAND_GESTURES_DATASET}")
    print()

    # STEP 2: live collection
    gesture_counts = Counter({t["id"]: 0 for t in targets.values()})

    detector = HandDetector()
    camera = Camera()

    print("=" * 60)
    print(" AI-HCI NEW GESTURE COLLECTOR ")
    print("=" * 60)
    print("Hold down a key to record ~500 samples for that gesture:")
    for key, target in targets.items():
        print(f"  {chr(key).upper()} : id {target['id']:>2} -- {target['name']}")
    print("  Q : Quit")
    print("=" * 60)

    current_key = None

    try:
        while camera.is_open():
            frame = camera.read()
            if frame is None:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                continue

            detection_result = detector.detect(frame)

            key = cv2.waitKey(1) & 0xFF
            if key in targets:
                current_key = key
                print(f"\nRecording : {targets[current_key]['name']}")
            elif key == ord('q'):
                break

            if detector.is_hand_present(detection_result):
                hand_landmarks = detector.get_landmarks(detection_result)
                detector.draw_landmarks(frame, hand_landmarks)
                processed_row = FeatureEngineer.normalize(hand_landmarks)

                if current_key is not None:
                    target = targets[current_key]
                    gesture_id, csv_path, name = target["id"], target["file"], target["name"]
                    current_count = gesture_counts[gesture_id]

                    if current_count < MAX_SAMPLES_PER_GESTURE:
                        full_row = list(processed_row) + [gesture_id]
                        with open(csv_path, mode="a", newline="") as f:
                            csv.writer(f).writerow(full_row)

                        gesture_counts[gesture_id] += 1

                        cv2.putText(frame, f"SAVING : {name}", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        cv2.putText(frame, f"{gesture_counts[gesture_id]}/{MAX_SAMPLES_PER_GESTURE}",
                                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, f"{name} FULL", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            y = 30
            cv2.putText(frame, "New Gesture Dashboard", (860, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 30
            for gesture_id in sorted(id_to_name.keys()):
                count = gesture_counts[gesture_id]
                color = (0, 0, 255) if count >= MAX_SAMPLES_PER_GESTURE else (255, 255, 255)
                cv2.putText(frame, f"{gesture_id} : {id_to_name[gesture_id]} ({count}/500)",
                            (840, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y += 25

            cv2.imshow("New Gesture Collector", frame)
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

    print()
    print("=" * 50)
    print("Collection finished.")
    print("Next: run merge_datasets.py, then dataset_tools/train_andcompare.py,")
    print("then dataset_tools/realtime_test.py to verify. See GESTURE_GUIDE.txt.")
    print("=" * 50)


if __name__ == "__main__":
    main()
