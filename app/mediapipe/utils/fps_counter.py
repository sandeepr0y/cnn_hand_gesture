"""
fps_counter.py

Simple rolling FPS counter for the HUD.
"""

import time


class FPSCounter:

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self._last_time = None
        self._fps = 0.0

    def tick(self):
        now = time.time()

        if self._last_time is None:
            self._last_time = now
            return self._fps

        delta = now - self._last_time
        self._last_time = now

        if delta > 0:
            instant_fps = 1.0 / delta
            self._fps = (self.smoothing * self._fps) + (
                (1 - self.smoothing) * instant_fps
            )

        return self._fps

    @property
    def fps(self):
        return self._fps
