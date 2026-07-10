"""
cooldown.py

A simple reusable cooldown timer. Used to prevent a single held gesture
from repeatedly firing an action every frame.
"""

import time


class Cooldown:

    def __init__(self, seconds):
        self.seconds = seconds
        self._last_fired = 0.0

    def ready(self):
        return (time.time() - self._last_fired) >= self.seconds

    def fire(self):
        self._last_fired = time.time()

    def try_fire(self):
        """Fire and return True only if the cooldown allows it."""
        if self.ready():
            self.fire()
            return True
        return False

    def reset(self):
        self._last_fired = 0.0
