"""
realtime_test.py

Real-time smoke test for the frozen SVM classifier (core/classifier.py),
reusing core.camera / core.detector / core.feature_engineering instead of
duplicating the normalize/draw logic.
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.core.camera import Camera
from app.mediapipe.core.detector import HandDetector
from app.mediapipe.core.feature_engineering import FeatureEngineer
from app.mediapipe.core.classifier import GestureClassifier

camera = Camera()
detector = HandDetector()
classifier = GestureClassifier()

print("Real-time testing window opened. Press 'q' to close.")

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
            gesture_id, confidence = classifier.predict(features)

            if confidence is not None:
                display_text = f"Gesture ID: {gesture_id} ({confidence * 100:.1f}%)"
            else:
                display_text = f"Gesture ID: {gesture_id}"

            cv2.putText(frame, display_text, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3, cv2.LINE_AA)

        cv2.imshow("Real-Time Gesture Classifier", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Real-time window terminated clean.")
