"""
hud.py

Displays a persistent mode indicator plus timed floating notifications.
Subscribes to the event manager so mode changes are announced
automatically without mode_manager needing to import the HUD directly.
"""

import cv2
import time

from app.mediapipe.config.config import HUD_DURATION


class HUD:

    def __init__(self, event_manager=None, fps_counter=None):
        self.message = ""
        self.start_time = 0
        self.duration = HUD_DURATION
        self.fps_counter = fps_counter
        self._current_mode = "NORMAL"

        if event_manager:
            event_manager.subscribe("MODE_ENTERED", self._on_mode_entered)

    def _on_mode_entered(self, payload):
        mode = payload["mode"] if payload else "NORMAL"
        self._current_mode = mode
        if mode == "NORMAL":
            self.show("Idle")
        else:
            self.show(f"{mode.title()} Mode Activated")

    def show(self, text):
        self.message = text
        self.start_time = time.time()

    def draw(self, frame, topk=None):
        h, w = frame.shape[:2]

        # Persistent status bar
        cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
        cv2.putText(
            frame,
            f"Mode: {self._current_mode}",
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        if self.fps_counter is not None:
            cv2.putText(
                frame,
                f"FPS: {self.fps_counter.fps:.0f}",
                (w - 130, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Timed notification
        if time.time() - self.start_time < self.duration:
            cv2.rectangle(frame, (20, 60), (420, 110), (40, 40, 40), -1)
            cv2.putText(
                frame,
                self.message,
                (35, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

        if topk:
            self._draw_topk(frame, topk)

        return frame

    def _draw_topk(self, frame, topk):
        h, w = frame.shape[:2]
        box_h = 30 + 22 * len(topk)
        x0, y0 = w - 220, 50
        cv2.rectangle(frame, (x0, y0), (w - 10, y0 + box_h), (40, 40, 40), -1)
        cv2.putText(
            frame, "Top predictions", (x0 + 10, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
        for i, (gesture_id, probability) in enumerate(topk):
            y = y0 + 42 + i * 22
            cv2.putText(
                frame, f"id {gesture_id:>2} : {probability * 100:5.1f}%",
                (x0 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
            )
