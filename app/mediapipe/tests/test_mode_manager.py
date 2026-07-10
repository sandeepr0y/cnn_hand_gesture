from app.mediapipe.core.event_manager import EventManager
from app.mediapipe.core.mode_manager import ModeManager


def test_starts_idle():
    mm = ModeManager()
    assert mm.get_mode() == ModeManager.NORMAL
    assert mm.is_idle()


def test_activation_from_idle_succeeds():
    mm = ModeManager()
    changed = mm.handle_command("ACTIVATE_MOUSE")

    assert changed is True
    assert mm.is_mouse()


def test_direct_mode_to_mode_transition_is_forbidden():
    mm = ModeManager()
    mm.handle_command("ACTIVATE_MOUSE")

    # Bible section 4.1: Mouse -> Drawing directly must never happen.
    changed = mm.handle_command("ACTIVATE_DRAWING")

    assert changed is False
    assert mm.is_mouse()


def test_exit_returns_to_idle():
    mm = ModeManager()
    mm.handle_command("ACTIVATE_DRAWING")

    changed = mm.handle_command("EXIT_MODE")

    assert changed is True
    assert mm.is_idle()


def test_exit_from_idle_is_a_no_op():
    mm = ModeManager()
    changed = mm.handle_command("EXIT_MODE")

    assert changed is False
    assert mm.is_idle()


def test_non_transition_command_does_nothing():
    mm = ModeManager()
    mm.handle_command("ACTIVATE_MOUSE")

    changed = mm.handle_command("LEFT_CLICK")

    assert changed is False
    assert mm.is_mouse()


def test_force_idle():
    mm = ModeManager()
    mm.handle_command("ACTIVATE_VOICE")

    mm.force_idle()

    assert mm.is_idle()


def test_activate_voice_while_already_in_voice_emits_relisten_event_and_stays_in_voice():
    events = []
    em = EventManager()
    em.subscribe("VOICE_RELISTEN_REQUESTED", lambda p: events.append(p))
    mm = ModeManager(em)

    mm.handle_command("ACTIVATE_VOICE")           # NORMAL -> VOICE
    changed = mm.handle_command("ACTIVATE_VOICE")  # re-trigger while already in VOICE

    assert changed is False
    assert mm.is_voice()
    assert len(events) == 1
