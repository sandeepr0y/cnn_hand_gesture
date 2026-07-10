"""
test.py

Real-time webcam smoke test for whichever model dataset_tools/
train_andcompare_v2.py picked as "best" (models/best_gesture_model.pkl).
This is a standalone diagnostic tool -- core/classifier.py is frozen to
the SVM specifically for the real application (main.py); this script lets
you eyeball the alternate/best-performing model instead.

Reuses core.camera / core.detector / core.feature_engineering rather than
duplicating that logic.
"""

import os
import sys

import cv2
import joblib
import numpy as np

# Allow running this script directly (`python app/mediapipe/test.py`) by
# putting the repo root on sys.path so the `app` package resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.mediapipe.config.config import PROJECT_ROOT, HAND_LANDMARK_MODEL
from app.mediapipe.core.camera import Camera
from app.mediapipe.core.detector import HandDetector
from app.mediapipe.core.feature_engineering import FeatureEngineer

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_gesture_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Run dataset_tools/train_andcompare_v2.py first."
    )

if not os.path.exists(HAND_LANDMARK_MODEL):
    raise FileNotFoundError(f"{HAND_LANDMARK_MODEL} not found.")

model = joblib.load(MODEL_PATH)

GESTURE_NAMES = {
    10: "Mouse Mode",
    11: "Drawing Mode",
    12: "Keyboard Mode",
    13: "Voice Mode",
    14: "Exit Mode",
}


def gesture_name(gesture_id):
    return GESTURE_NAMES.get(gesture_id, f"Gesture {gesture_id}")


camera = Camera()
detector = HandDetector()

print("Gesture test window opened. Press 'q' to quit.")

try:
    while True:
        frame = camera.read()
        if frame is None:
            continue

        detection_result = detector.detect(frame)

        if detector.is_hand_present(detection_result):
            hand_landmarks = detector.get_landmarks(detection_result)
            detector.draw_landmarks(frame, hand_landmarks)

            features = FeatureEngineer.normalize(hand_landmarks)
            prediction = int(model.predict([features])[0])

            try:
                probabilities = model.predict_proba([features])[0]
                confidence = np.max(probabilities) * 100
                display_text = f"{gesture_name(prediction)} ({confidence:.1f}%)"
            except (AttributeError, NotImplementedError):
                display_text = gesture_name(prediction)

            color = (255, 0, 0)
        else:
            display_text = "No hand detected"
            color = (0, 0, 255)

        cv2.putText(frame, display_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, color, 3, cv2.LINE_AA)

        cv2.imshow("Gesture Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Gesture test window closed.")
