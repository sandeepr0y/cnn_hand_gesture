"""
mode_manager.py

The Mode Manager acts as the traffic controller for the entire
application. Only one interaction mode may be active at a time, and every
mode always returns to NORMAL (Idle) before another mode can be entered
(Developer Bible section 4.1 -- direct Mouse -> Drawing style transitions
are forbidden).
"""

import time

from app.mediapipe.config.config import MODE_NORMAL, MODE_MOUSE, MODE_DRAWING, MODE_KEYBOARD, MODE_VOICE

_ACTIVATION_TO_MODE = {
    "ACTIVATE_MOUSE": MODE_MOUSE,
    "ACTIVATE_DRAWING": MODE_DRAWING,
    "ACTIVATE_KEYBOARD": MODE_KEYBOARD,
    "ACTIVATE_VOICE": MODE_VOICE,
}


class ModeManager:

    NORMAL = MODE_NORMAL
    MOUSE = MODE_MOUSE
    DRAWING = MODE_DRAWING
    KEYBOARD = MODE_KEYBOARD
    VOICE = MODE_VOICE

    def __init__(self, event_manager=None):
        self.current_mode = self.NORMAL
        self.previous_mode = self.NORMAL
        self.mode_start_time = time.time()
        self.events = event_manager

    def set_mode(self, new_mode):
        if new_mode == self.current_mode:
            return

        self.previous_mode = self.current_mode
        self.current_mode = new_mode
        self.mode_start_time = time.time()

        if self.events:
            self.events.emit("MODE_EXITED", {"mode": self.previous_mode})
            self.events.emit("MODE_ENTERED", {"mode": self.current_mode})

    def handle_command(self, command):
        """
        Apply a GestureCommand.command string (e.g. "ACTIVATE_MOUSE",
        "EXIT_MODE") to the state machine, enforcing the Idle-first
        transition rule.

        Returns
        -------
        bool
            True if the mode actually changed.
        """
        if command is None:
            return False

        if command == "EXIT_MODE":
            if self.current_mode != self.NORMAL:
                self.set_mode(self.NORMAL)
                return True
            return False

        target_mode = _ACTIVATION_TO_MODE.get(command)
        if target_mode is not None:
            if self.current_mode == self.NORMAL:
                self.set_mode(target_mode)
                return True
            if command == "ACTIVATE_VOICE" and self.current_mode == self.VOICE:
                # Re-triggering the Voice activation pose while already in
                # Voice mode starts a new listening round in the same
                # conversation, rather than being a no-op.
                if self.events:
                    self.events.emit("VOICE_RELISTEN_REQUESTED", {"mode": self.current_mode})
            return False

        # Not a mode-transition command (an in-mode interaction gesture).
        return False

    def force_idle(self):
        """Used for hand-loss timeout / error recovery."""
        self.set_mode(self.NORMAL)

    def get_mode(self):
        return self.current_mode

    def get_previous_mode(self):
        return self.previous_mode

    def mode_duration(self):
        return time.time() - self.mode_start_time

    def is_idle(self):
        return self.current_mode == self.NORMAL

    def is_mouse(self):
        return self.current_mode == self.MOUSE

    def is_drawing(self):
        return self.current_mode == self.DRAWING

    def is_keyboard(self):
        return self.current_mode == self.KEYBOARD

    def is_voice(self):
        return self.current_mode == self.VOICE
