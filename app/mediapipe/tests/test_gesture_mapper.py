from app.mediapipe.config.config import (
    GESTURE_CONFIRMATION_FRAMES,
    MODE_MOUSE,
    MODE_KEYBOARD,
    MODE_VOICE,
    GESTURE_ACTION_MAP,
)
from app.mediapipe.core.gesture_mapper import GestureMapper


HIGH_CONFIDENCE = 0.95
LOW_CONFIDENCE = 0.10


def _confirm(mapper, gesture_id, mode, confidence=HIGH_CONFIDENCE):
    """Feed the same gesture enough times to satisfy stability, returning
    the last (i.e. first non-None) result."""
    result = None
    for _ in range(GESTURE_CONFIRMATION_FRAMES):
        result = mapper.map(gesture_id, confidence, mode)
    return result


def test_low_confidence_is_rejected():
    mapper = GestureMapper()
    result = _confirm(mapper, gesture_id=1, mode=MODE_MOUSE, confidence=LOW_CONFIDENCE)
    assert result is None


def test_no_hand_returns_none():
    mapper = GestureMapper()
    assert mapper.map(None, None, MODE_MOUSE) is None


def test_requires_stability_before_confirming():
    mapper = GestureMapper()

    for _ in range(GESTURE_CONFIRMATION_FRAMES - 1):
        assert mapper.map(4, HIGH_CONFIDENCE, MODE_MOUSE) is None

    result = mapper.map(4, HIGH_CONFIDENCE, MODE_MOUSE)
    assert result is not None
    assert result.command == "LEFT_CLICK"


def test_cooldown_blocks_immediate_repeat():
    mapper = GestureMapper()
    first = _confirm(mapper, gesture_id=1, mode=MODE_MOUSE)
    assert first is not None

    second = mapper.map(1, HIGH_CONFIDENCE, MODE_MOUSE)
    assert second is None


def test_mode_activation_gesture_is_mode_independent():
    mapper = GestureMapper()
    result = _confirm(mapper, gesture_id=10, mode=MODE_MOUSE)

    assert result is not None
    assert result.command == "ACTIVATE_MOUSE"


def test_unmapped_gesture_resolves_to_none():
    mapper = GestureMapper()
    # Gesture id 0 has no entry in MODE_MOUSE's table (cursor tracking is
    # continuous/mode-gated, not triggered by any specific gesture id).
    result = _confirm(mapper, gesture_id=0, mode=MODE_MOUSE)
    assert result is None


def test_raw_action_ignores_stability_and_cooldown():
    mapper = GestureMapper()
    # A single call (no stability buildup) should still resolve the action,
    # and repeated calls are not gated by any cooldown -- this is the
    # continuous-hold path DRAG_HOLD relies on.
    assert mapper.raw_action(8, HIGH_CONFIDENCE, MODE_MOUSE) == "DRAG_HOLD"
    assert mapper.raw_action(8, HIGH_CONFIDENCE, MODE_MOUSE) == "DRAG_HOLD"


def test_stop_listening_mapped_in_voice_mode():
    mapper = GestureMapper()
    result = _confirm(mapper, gesture_id=0, mode=MODE_VOICE)
    assert result is not None
    assert result.command == "STOP_LISTENING"


def test_submit_mapped_in_keyboard_mode():
    mapper = GestureMapper()
    result = _confirm(mapper, gesture_id=8, mode=MODE_KEYBOARD)
    assert result is not None
    assert result.command == "SUBMIT"


def test_same_gesture_id_means_different_things_per_mode():
    # Core design point: one 15-class classifier, each mode's table
    # independently reinterprets the same raw gesture id.
    assert GESTURE_ACTION_MAP[MODE_MOUSE][8] == "DRAG_HOLD"
    assert GESTURE_ACTION_MAP[MODE_KEYBOARD][8] == "SUBMIT"
