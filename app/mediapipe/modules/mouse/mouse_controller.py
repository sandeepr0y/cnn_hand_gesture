"""
mouse_controller.py

Translates hand position and gesture commands into operating system mouse
events. This is the only module allowed to call pyautogui for cursor/mouse
control.

Cursor tracking is continuous (driven by raw wrist position every frame
the Mouse Mode is active) and is intentionally decoupled from discrete
gesture confirmation -- only click/scroll actions go through the Gesture
Mapper's stability+cooldown pipeline. DRAG_HOLD is also continuous (read
via raw_action every frame): the drag is active only while the drag pose
is recognized and releases the instant it is lost.
"""

import pyautogui

from app.mediapipe.config.config import CURSOR_SMOOTHING, CURSOR_MARGIN_PERCENT, SCROLL_AMOUNT
from app.mediapipe.modules.shared.smoothing import ema
from app.mediapipe.utils.coordinate_utils import landmark_to_screen
from app.mediapipe.utils.logger import get_logger

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

log = get_logger(__name__)

WRIST = 0


class MouseController:

    def __init__(self):
        self.screen_width, self.screen_height = pyautogui.size()
        self._smoothed_x = None
        self._smoothed_y = None
        self._dragging = False

    def update_cursor(self, landmarks):
        """
        Move the cursor based on the wrist landmark. No-op if landmarks
        are empty (no hand present).
        """
        if not landmarks:
            return

        wrist = landmarks[WRIST]
        target_x, target_y = landmark_to_screen(
            wrist, self.screen_width, self.screen_height,
            margin=CURSOR_MARGIN_PERCENT / 100,
        )

        self._smoothed_x = ema(self._smoothed_x, target_x, CURSOR_SMOOTHING)
        self._smoothed_y = ema(self._smoothed_y, target_y, CURSOR_SMOOTHING)

        try:
            pyautogui.moveTo(int(self._smoothed_x), int(self._smoothed_y))
        except pyautogui.FailSafeException:
            log.warning("pyautogui failsafe triggered, skipping move")

    def execute(self, command):
        """Execute a discrete mouse GestureCommand.command string."""
        try:
            if command == "LEFT_CLICK":
                pyautogui.click(button="left")
            elif command == "RIGHT_CLICK":
                pyautogui.click(button="right")
            elif command == "DOUBLE_CLICK":
                pyautogui.doubleClick()
            elif command == "SCROLL_UP":
                pyautogui.scroll(SCROLL_AMOUNT)
            elif command == "SCROLL_DOWN":
                pyautogui.scroll(-SCROLL_AMOUNT)
        except Exception:
            log.exception("mouse action %s failed", command)

    def set_dragging(self, active):
        """
        Continuous DRAG_HOLD handler, called every frame with whether the
        drag pose is currently recognized. Starts the drag the moment the
        pose appears, drops it the instant the pose is no longer detected.
        """
        try:
            if active and not self._dragging:
                pyautogui.mouseDown()
                self._dragging = True
            elif not active and self._dragging:
                pyautogui.mouseUp()
                self._dragging = False
        except Exception:
            log.exception("drag update failed")

    def release(self):
        """Called on mode exit so a stuck drag doesn't persist."""
        if self._dragging:
            try:
                pyautogui.mouseUp()
            except Exception:
                pass
            self._dragging = False
        self._smoothed_x = None
        self._smoothed_y = None
