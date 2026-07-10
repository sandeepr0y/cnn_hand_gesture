"""
detector.py

Detects hands using MediaPipe and returns landmarks. This is the only
module allowed to communicate directly with MediaPipe.
"""

import mediapipe as mp
import cv2

from app.mediapipe.config.config import HAND_LANDMARK_MODEL, MAX_NUM_HANDS


class HandDetector:

    def __init__(self):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_LANDMARK_MODEL),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=MAX_NUM_HANDS,
        )

        self.detector = HandLandmarker.create_from_options(options)

    def detect(self, frame):
        """
        Detect hands in a BGR frame.

        Returns
        -------
        detection_result
            MediaPipe HandLandmarkerResult. Use is_hand_present() and
            get_landmarks() to interact with it rather than the raw
            MediaPipe object directly.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.detector.detect(mp_image)

    @staticmethod
    def is_hand_present(detection_result):
        return bool(detection_result and detection_result.hand_landmarks)

    @staticmethod
    def get_landmarks(detection_result):
        if not HandDetector.is_hand_present(detection_result):
            return []
        return detection_result.hand_landmarks[0]

    @staticmethod
    def draw_landmarks(frame, landmark_list):
        h, w, _ = frame.shape
        for lm in landmark_list:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
        return frame

    def close(self):
        self.detector.close()
