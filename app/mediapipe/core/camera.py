"""
camera.py

Responsible for webcam initialization and frame acquisition.

Must never detect hands, normalize landmarks, run AI, draw UI, or execute
mouse actions.
"""

import cv2

from app.mediapipe.config.config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, FPS


class Camera:

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)

    def start(self):
        if not self.cap.isOpened():
            self.cap.open(CAMERA_INDEX)

    def is_open(self):
        return self.cap.isOpened()

    def read(self):
        success, frame = self.cap.read()

        if not success:
            return None

        return cv2.flip(frame, 1)

    def stop(self):
        self.release()

    def release(self):
        self.cap.release()
