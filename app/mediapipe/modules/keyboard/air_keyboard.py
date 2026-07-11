"""
air_keyboard.py

Converts air-written strokes into typed text. Per Developer Bible
Decision 005, this module does NOT implement a second drawing system --
it reuses DrawingEngine for stroke capture, then feeds the rendered
stroke image through the handwriting recognizer, corrects the result with
the local LLM, and types it into whichever window has focus.

Workflow per word: start_writing() -> append_point() (many) -> enter()
(OCR the current strokes, spelling-correct with the LLM, and type the
word immediately -- one gesture per word, no separate submit step).
backspace()/redo() undo/redo the most recently typed word by sending
real OS keystrokes, so they act on whatever is actually on screen, not
just this module's own bookkeeping.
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
        self.words = []  # history of words actually typed, for backspace/redo
        self._redo_stack = []
        self._writing = False

    def trace(self, active, landmarks):
        """
        Call every frame while Keyboard Mode is active. `active` is True
        while the WRITE gesture is held -- each hold/release cycle commits
        one stroke (one letter), and multiple strokes accumulate until
        enter() crops, recognizes, and types the whole word.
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

    def _recognize_current_strokes(self):
        """Crop the current stroke's bounding box and read it with the
        vision LLM. Returns the raw recognized word, or None."""
        strokes = self.drawing_engine.canvas.strokes
        all_points = [p for stroke in strokes for p in stroke.points]
        if not all_points:
            return None

        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        pad = 10
        x0 = max(min(xs) - pad, 0)
        y0 = max(min(ys) - pad, 0)
        x1 = min(max(xs) + pad, self.drawing_engine.width)
        y1 = min(max(ys) + pad, self.drawing_engine.height)

        rendered = self.drawing_engine.canvas.render()
        crop = rendered[y0:y1, x0:x1]

        if crop.size == 0 or not np.any(crop):
            return None
        return handwriting_recognizer.recognize(crop, self.llm_client)

    def enter(self):
        """Recognize the currently drawn word, spelling-correct it with
        the local LLM, and type it immediately into whichever window has
        focus. One gesture commits one word -- there is no separate
        submit step."""
        self._stop_writing()

        raw_word = self._recognize_current_strokes()
        self.drawing_engine.clear_canvas()

        if not raw_word:
            log.warning("no word recognized (vision LLM unavailable or empty stroke)")
            return

        prompt = (
            "Fix any spelling/OCR errors in this single handwritten word "
            f"and return ONLY the corrected word, nothing else:\n\n{raw_word}"
        )
        corrected = self.llm_client.send_prompt(prompt) if self.llm_client else raw_word
        corrected = (corrected or raw_word).strip()

        try:
            pyautogui.typewrite(corrected + " ", interval=0.01)
        except Exception:
            log.exception("failed to type '%s'", corrected)
            return

        self.words.append(corrected)
        self._redo_stack.clear()  # a new commit invalidates any pending redo
        log.info("typed word: %s", corrected)

    def backspace(self):
        """Delete the most recently typed word from whatever's on screen
        (real backspace keystrokes, not just internal bookkeeping) and
        remember it so redo() can restore it."""
        if not self.words:
            return
        word = self.words.pop()
        self._redo_stack.append(word)
        try:
            pyautogui.press("backspace", presses=len(word) + 1)  # +1 for the trailing space
        except Exception:
            log.exception("failed to backspace '%s'", word)

    def redo(self):
        """Retype the word most recently removed by backspace()."""
        if not self._redo_stack:
            return
        word = self._redo_stack.pop()
        try:
            pyautogui.typewrite(word + " ", interval=0.01)
        except Exception:
            log.exception("failed to redo '%s'", word)
            return
        self.words.append(word)

    def clear(self):
        """Reset this module's own state (called on Keyboard mode exit).
        Does not attempt to undo text already typed into other windows."""
        self.words = []
        self._redo_stack.clear()
        self.drawing_engine.clear_canvas()

    def draw(self, frame):
        return self.drawing_engine.draw(frame)
