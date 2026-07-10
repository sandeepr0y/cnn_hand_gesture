"""
air_keyboard.py

Converts air-written strokes into typed text. Per Developer Bible
Decision 005, this module does NOT implement a second drawing system --
it reuses DrawingEngine for stroke capture, then feeds the rendered
stroke image through the handwriting recognizer, corrects the result with
the local LLM, and types it into whichever window has focus.

Workflow per word: start_writing() -> append_point() (many) ->
finish_word() (OCR the word into the buffer) -> ... -> submit_to_llm()
(LLM-correct the whole buffered sentence and type it).
"""

import numpy as np
import pyautogui

from app.mediapipe.modules.drawing.drawing_engine import DrawingEngine
from app.mediapipe.modules.keyboard import handwriting_recognizer
from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)


class AirKeyboard:

    def __init__(self, width, height, llm_client):
        self.drawing_engine = DrawingEngine(width, height)
        self.llm_client = llm_client
        self.words = []
        self._writing = False

    def trace(self, active, landmarks):
        """
        Call every frame while Keyboard Mode is active. `active` is True
        while the WRITE gesture is held -- each hold/release cycle commits
        one stroke (one letter), and multiple strokes accumulate until
        finish_word() crops and OCRs the whole word.
        """
        if active:
            if not self._writing:
                self.start_writing()
            self.append_point(landmarks)
        elif self._writing:
            self._stop_writing()

    def start_writing(self):
        self.drawing_engine.start_stroke()
        self._writing = True

    def append_point(self, landmarks):
        if self._writing:
            self.drawing_engine.continue_stroke(landmarks)

    def _stop_writing(self):
        self.drawing_engine.stop_stroke()
        self._writing = False

    def finish_word(self):
        """Crop the current stroke's bounding box and OCR it into a word."""
        self._stop_writing()

        strokes = self.drawing_engine.canvas.strokes
        all_points = [p for stroke in strokes for p in stroke.points]

        if not all_points:
            return

        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        pad = 10
        x0 = max(min(xs) - pad, 0)
        y0 = max(min(ys) - pad, 0)
        x1 = min(max(xs) + pad, self.drawing_engine.width)
        y1 = min(max(ys) + pad, self.drawing_engine.height)

        rendered = self.drawing_engine.canvas.render()
        crop = rendered[y0:y1, x0:x1]

        word = None
        if crop.size > 0 and np.any(crop):
            word = handwriting_recognizer.recognize(crop, self.llm_client)

        if word:
            self.words.append(word)
            log.info("recognized word: %s", word)
        else:
            log.warning("no word recognized (vision LLM unavailable or empty stroke)")

        self.drawing_engine.clear_canvas()

    def backspace(self):
        if self.words:
            self.words.pop()

    def add_space(self):
        self.words.append(" ")

    def submit_to_llm(self):
        """Correct the buffered sentence with the local LLM and type it."""
        if not self.words:
            return

        raw_text = " ".join(w for w in self.words if w != " ").strip()
        if not raw_text:
            self.clear()
            return

        prompt = (
            "Fix any spelling/OCR errors in this handwritten text and "
            f"return ONLY the corrected text, nothing else:\n\n{raw_text}"
        )
        corrected = self.llm_client.send_prompt(prompt) if self.llm_client else raw_text
        corrected = (corrected or raw_text).strip()

        try:
            pyautogui.typewrite(corrected + " ", interval=0.01)
        except Exception:
            log.exception("failed to type corrected text")

        self.clear()

    def clear(self):
        self.words = []
        self.drawing_engine.clear_canvas()

    def draw(self, frame):
        return self.drawing_engine.draw(frame)
