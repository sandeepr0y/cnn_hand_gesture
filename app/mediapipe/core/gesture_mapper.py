"""
gesture_mapper.py

The Gesture Mapping Engine -- the brain of the interaction system. Converts
raw classifier predictions into semantic GestureCommand objects. This is
the only component allowed to interpret what a gesture ID means.

Must never move the cursor, draw, execute voice commands, or otherwise
touch the operating system directly -- those responsibilities belong to
the interaction modules.
"""

from dataclasses import dataclass
from typing import Optional

from app.mediapipe.config.config import (
    MIN_GESTURE_CONFIDENCE,
    GESTURE_CONFIRMATION_FRAMES,
    GESTURE_COOLDOWN,
    MODE_ACTIVATION_MAP,
    GESTURE_ACTION_MAP,
)
from app.mediapipe.modules.shared.cooldown import Cooldown
from app.mediapipe.modules.shared.gesture_timer import GestureStabilityTracker


@dataclass
class GestureCommand:
    command: str
    mode: str
    gesture_id: int
    confidence: float


class GestureMapper:

    def __init__(self):
        self._stability = GestureStabilityTracker(GESTURE_CONFIRMATION_FRAMES)
        self._cooldowns = {}

    def _cooldown_for(self, command):
        if command not in self._cooldowns:
            self._cooldowns[command] = Cooldown(GESTURE_COOLDOWN)
        return self._cooldowns[command]

    def map(self, gesture_id, confidence, mode) -> Optional[GestureCommand]:
        """
        Parameters
        ----------
        gesture_id : int or None
            None means no hand / no prediction this frame.
        confidence : float or None
        mode : str
            Current ModeManager mode.

        Returns
        -------
        GestureCommand or None
        """
        if gesture_id is None or confidence is None:
            self._stability.reset()
            return None

        if confidence < MIN_GESTURE_CONFIDENCE:
            self._stability.reset()
            return None

        if not self._stability.update(gesture_id):
            return None

        command = self._resolve_command(gesture_id, mode)
        if command is None:
            return None

        cooldown = self._cooldown_for(command)
        if not cooldown.try_fire():
            return None

        return GestureCommand(
            command=command,
            mode=mode,
            gesture_id=gesture_id,
            confidence=confidence,
        )

    @staticmethod
    def _resolve_command(gesture_id, mode):
        if gesture_id in MODE_ACTIVATION_MAP:
            return MODE_ACTIVATION_MAP[gesture_id]

        mode_table = GESTURE_ACTION_MAP.get(mode, {})
        return mode_table.get(gesture_id)

    def raw_action(self, gesture_id, confidence, mode):
        """
        Look up the action for the current raw (unconfirmed, uncooled-down)
        prediction. Used by continuous-input modes (Drawing/Keyboard) that
        need to know "is this gesture being held right now" every frame,
        as opposed to the one-shot, debounced GestureCommand from map().
        """
        if gesture_id is None or confidence is None:
            return None
        if confidence < MIN_GESTURE_CONFIDENCE:
            return None
        return self._resolve_command(gesture_id, mode)

    def reset(self):
        self._stability.reset()
