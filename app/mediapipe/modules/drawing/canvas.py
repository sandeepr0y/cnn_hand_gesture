"""
canvas.py

The virtual drawing surface. Stores strokes as point lists (not raw
pixels) so undo/replay/export stay easy, then rasterizes them onto a
persistent overlay image blended with the live camera frame.
"""

import time

import cv2
import numpy as np

from app.mediapipe.config.config import BRUSH_COLOR, BRUSH_SIZE, ERASER_SIZE


class Stroke:

    def __init__(self, color=BRUSH_COLOR, thickness=BRUSH_SIZE):
        self.points = []
        self.color = color
        self.thickness = thickness
        self.started_at = time.time()
        self.ended_at = None

    def add_point(self, point):
        self.points.append(point)

    def finish(self):
        self.ended_at = time.time()


class Canvas:

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.strokes = []
        self._layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._dirty = True

    def add_stroke(self, stroke):
        self.strokes.append(stroke)
        self._dirty = True

    def erase_near(self, point, radius=ERASER_SIZE):
        """Remove points within `radius` of `point` from every stroke."""
        x0, y0 = point
        changed = False

        remaining_strokes = []
        for stroke in self.strokes:
            kept_points = [
                p for p in stroke.points
                if (p[0] - x0) ** 2 + (p[1] - y0) ** 2 > radius ** 2
            ]
            if kept_points:
                stroke.points = kept_points
                remaining_strokes.append(stroke)
            else:
                changed = True

        if len(remaining_strokes) != len(self.strokes):
            changed = True

        self.strokes = remaining_strokes
        if changed:
            self._dirty = True

    def clear(self):
        self.strokes = []
        self._dirty = True

    def render(self):
        if self._dirty:
            self._layer = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            for stroke in self.strokes:
                for i in range(1, len(stroke.points)):
                    cv2.line(
                        self._layer,
                        stroke.points[i - 1],
                        stroke.points[i],
                        stroke.color,
                        stroke.thickness,
                    )
            self._dirty = False
        return self._layer

    def composite_onto(self, frame):
        layer = self.render()
        mask = np.any(layer != 0, axis=2)
        frame[mask] = layer[mask]
        return frame

    def save(self, path):
        cv2.imwrite(path, self.render())
