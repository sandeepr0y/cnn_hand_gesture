import time

from app.mediapipe.modules.shared.cooldown import Cooldown
from app.mediapipe.modules.shared.gesture_timer import GestureStabilityTracker
from app.mediapipe.modules.shared.smoothing import ema


def test_cooldown_blocks_until_elapsed():
    cooldown = Cooldown(seconds=0.05)

    assert cooldown.try_fire() is True
    assert cooldown.try_fire() is False

    time.sleep(0.06)
    assert cooldown.ready() is True


def test_cooldown_reset():
    cooldown = Cooldown(seconds=10)
    cooldown.fire()
    assert cooldown.ready() is False

    cooldown.reset()
    assert cooldown.ready() is True


def test_gesture_stability_requires_consecutive_frames():
    tracker = GestureStabilityTracker(required_frames=3)

    assert tracker.update(5) is False
    assert tracker.update(5) is False
    assert tracker.update(5) is True


def test_gesture_stability_resets_on_change():
    tracker = GestureStabilityTracker(required_frames=2)

    assert tracker.update(5) is False
    assert tracker.update(6) is False  # streak reset, not the same gesture
    assert tracker.update(6) is True


def test_ema_first_sample_passthrough():
    assert ema(None, 10, alpha=0.5) == 10


def test_ema_smooths_toward_new_value():
    result = ema(0, 10, alpha=0.5)
    assert result == 5
