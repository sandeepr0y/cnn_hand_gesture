"""
gesture_timer.py

Tracks how many consecutive frames the same gesture ID has been predicted,
so the Gesture Mapping Engine can require stability before confirming a
gesture (Developer Bible section 4.3).
"""


class GestureStabilityTracker:

    def __init__(self, required_frames):
        self.required_frames = required_frames
        self._last_gesture_id = None
        self._streak = 0

    def update(self, gesture_id):
        """
        Feed the latest predicted gesture ID.

        Returns
        -------
        bool
            True once `gesture_id` has been seen for `required_frames`
            consecutive updates.
        """
        if gesture_id == self._last_gesture_id:
            self._streak += 1
        else:
            self._last_gesture_id = gesture_id
            self._streak = 1

        return self._streak >= self.required_frames

    def reset(self):
        self._last_gesture_id = None
        self._streak = 0
