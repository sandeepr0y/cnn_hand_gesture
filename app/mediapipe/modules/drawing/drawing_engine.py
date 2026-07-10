"""
drawing_engine.py

Drives a Canvas from index-fingertip motion. Drawing only occurs while the
DRAW gesture is held; erasing while the ERASE gesture is held. This engine
is also reused by the Air Keyboard module (Developer Bible Decision 005)
for capturing handwriting strokes.
"""

import os
import time

import cv2

from app.mediapipe.config.config import SAVED_DRAWINGS_FOLDER
from app.mediapipe.modules.drawing.canvas import Canvas, Stroke
from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)

INDEX_FINGERTIP = 8


class DrawingEngine:

    def __init__(self, width, height):
        self.canvas = Canvas(width, height)
        self.width = width
        self.height = height
        self._active_stroke = None

    def _fingertip_pixel(self, landmarks):
        if not landmarks:
            return None
        lm = landmarks[INDEX_FINGERTIP]
        return int(lm.x * self.width), int(lm.y * self.height)

    def trace(self, active, landmarks):
        """Call every frame while the DRAW gesture may be held."""
        if active:
            self.continue_stroke(landmarks)
        elif self._active_stroke is not None:
            self.stop_stroke()

    def start_stroke(self):
        self._active_stroke = Stroke()

    def continue_stroke(self, landmarks):
        point = self._fingertip_pixel(landmarks)
        if point is None:
            return

        if self._active_stroke is None:
            self.start_stroke()

        self._active_stroke.add_point(point)

    def stop_stroke(self):
        if self._active_stroke is not None:
            self._active_stroke.finish()
            if len(self._active_stroke.points) > 1:
                self.canvas.add_stroke(self._active_stroke)
            self._active_stroke = None

    def erase(self, landmarks):
        point = self._fingertip_pixel(landmarks)
        if point is not None:
            self.canvas.erase_near(point)

    def clear_canvas(self):
        self.stop_stroke()
        self.canvas.clear()

    def save_canvas(self):
        os.makedirs(SAVED_DRAWINGS_FOLDER, exist_ok=True)
        filename = f"drawing_{int(time.time())}.png"
        path = os.path.join(SAVED_DRAWINGS_FOLDER, filename)
        self.canvas.save(path)
        log.info("saved drawing to %s", path)
        return path

    def draw(self, frame):
        frame = self.canvas.composite_onto(frame)

        # Render the in-progress stroke too, so drawing feels live even
        # before the stroke is committed to the canvas on stop_stroke().
        if self._active_stroke and len(self._active_stroke.points) > 1:
            for i in range(1, len(self._active_stroke.points)):
                cv2.line(
                    frame,
                    self._active_stroke.points[i - 1],
                    self._active_stroke.points[i],
                    self._active_stroke.color,
                    self._active_stroke.thickness,
                )

        return frame
