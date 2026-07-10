"""
runtime.py

The reusable AI-HCI engine: subsystem wiring (build_app) and the
per-frame processing pipeline (process_frame), with zero display or
camera-ownership coupling. Extracted from main.py so the exact same
engine can be driven either by main.py's own cv2.imshow loop (standalone
use) or by an external host application's frame loop (e.g. a QThread in
a different app that owns the camera and its own GUI).

Pipeline (per frame, repeats however the caller drives it):
  Detect Hand -> Normalize Landmarks -> Predict Gesture -> Gesture
  Mapping -> Mode Manager -> Execute Module -> Draw HUD
"""

import time

from app.mediapipe.core.gesture_mapper import GestureMapper
from app.mediapipe.core.mode_manager import ModeManager
from app.mediapipe.core.event_manager import EventManager
from app.mediapipe.core.hud import HUD

from app.mediapipe.modules.mouse.mouse_controller import MouseController
from app.mediapipe.modules.drawing.drawing_engine import DrawingEngine
from app.mediapipe.modules.keyboard.air_keyboard import AirKeyboard
from app.mediapipe.modules.voice.llm_client import LLMClient
from app.mediapipe.modules.voice.voice_assistant import VoiceAssistant

from app.mediapipe.utils.fps_counter import FPSCounter
from app.mediapipe.utils.logger import get_logger

log = get_logger("runtime")


def build_app(frame_width, frame_height):
    """Initialize every subsystem. Kept separate from process_frame for testability."""
    event_manager = EventManager()
    mode_manager = ModeManager(event_manager)
    fps_counter = FPSCounter()
    hud = HUD(event_manager, fps_counter)

    mouse_controller = MouseController()
    drawing_engine = DrawingEngine(frame_width, frame_height)
    llm_client = LLMClient()
    air_keyboard = AirKeyboard(frame_width, frame_height, llm_client)
    voice_assistant = VoiceAssistant(llm_client, event_manager)

    def _on_mode_exited(payload):
        mode = payload["mode"] if payload else None
        if mode == ModeManager.MOUSE:
            mouse_controller.release()
        elif mode == ModeManager.DRAWING:
            drawing_engine.stop_stroke()
        elif mode == ModeManager.KEYBOARD:
            air_keyboard.clear()
        elif mode == ModeManager.VOICE:
            voice_assistant.reset_session()

    def _on_mode_entered(payload):
        mode = payload["mode"] if payload else None
        if mode == ModeManager.VOICE:
            voice_assistant.start_listening()

    def _on_voice_relisten_requested(payload):
        voice_assistant.start_listening()

    event_manager.subscribe("MODE_EXITED", _on_mode_exited)
    event_manager.subscribe("MODE_ENTERED", _on_mode_entered)
    event_manager.subscribe("VOICE_RELISTEN_REQUESTED", _on_voice_relisten_requested)

    return {
        "event_manager": event_manager,
        "mode_manager": mode_manager,
        "hud": hud,
        "fps_counter": fps_counter,
        "gesture_mapper": GestureMapper(),
        "mouse_controller": mouse_controller,
        "drawing_engine": drawing_engine,
        "air_keyboard": air_keyboard,
        "voice_assistant": voice_assistant,
    }


def process_frame(app, detector, feature_engineer, classifier, frame, last_hand_seen,
                   confidence_topk, hand_lost_timeout):
    """
    Run one frame through the full detect -> classify -> map -> dispatch
    -> draw pipeline. Mutates/returns `frame`; does not display it and
    does not touch the camera. Returns (frame, last_hand_seen).
    """
    mode_manager = app["mode_manager"]
    gesture_mapper = app["gesture_mapper"]
    hud = app["hud"]
    fps_counter = app["fps_counter"]
    mouse_controller = app["mouse_controller"]
    drawing_engine = app["drawing_engine"]
    air_keyboard = app["air_keyboard"]
    voice_assistant = app["voice_assistant"]

    detection_result = detector.detect(frame)
    hand_present = detector.is_hand_present(detection_result)
    landmarks = detector.get_landmarks(detection_result)

    gesture_id, confidence = (None, None)
    topk = None

    if hand_present:
        last_hand_seen = time.time()
        detector.draw_landmarks(frame, landmarks)
        features = feature_engineer.normalize(landmarks)
        gesture_id, confidence = classifier.predict(features)
        topk = classifier.predict_topk(features, k=confidence_topk)
    else:
        if (
            not mode_manager.is_idle()
            and time.time() - last_hand_seen > hand_lost_timeout
        ):
            log.info("hand lost, returning to idle")
            mode_manager.force_idle()

    mode = mode_manager.get_mode()

    # Discrete, debounced command (mode switches, clicks, etc.)
    command_obj = gesture_mapper.map(gesture_id, confidence, mode)
    if command_obj is not None:
        changed = mode_manager.handle_command(command_obj.command)
        if not changed:
            _dispatch_discrete(
                command_obj, mode_manager, mouse_controller,
                drawing_engine, air_keyboard, voice_assistant,
            )
        mode = mode_manager.get_mode()

    # Continuous, per-frame actions (cursor tracking, strokes)
    raw_action = gesture_mapper.raw_action(gesture_id, confidence, mode)
    _dispatch_continuous(
        mode_manager, raw_action, landmarks, hand_present,
        mouse_controller, drawing_engine, air_keyboard,
    )

    if mode_manager.is_drawing():
        frame = drawing_engine.draw(frame)
    elif mode_manager.is_keyboard():
        frame = air_keyboard.draw(frame)

    fps_counter.tick()
    frame = hud.draw(frame, topk=topk)

    return frame, last_hand_seen


def _dispatch_discrete(
    command_obj, mode_manager, mouse_controller, drawing_engine,
    air_keyboard, voice_assistant,
):
    command = command_obj.command

    if mode_manager.is_mouse():
        if command in ("LEFT_CLICK", "RIGHT_CLICK", "DOUBLE_CLICK",
                        "SCROLL_UP", "SCROLL_DOWN"):
            mouse_controller.execute(command)

    elif mode_manager.is_drawing():
        if command == "CLEAR_CANVAS":
            drawing_engine.clear_canvas()
        elif command == "SAVE_CANVAS":
            drawing_engine.save_canvas()

    elif mode_manager.is_keyboard():
        if command == "FINISH_WORD":
            air_keyboard.finish_word()
        elif command == "BACKSPACE":
            air_keyboard.backspace()
        elif command == "SPACE":
            air_keyboard.add_space()
        elif command == "SUBMIT":
            air_keyboard.submit_to_llm()

    elif mode_manager.is_voice():
        if command == "STOP_LISTENING":
            voice_assistant.stop_and_submit()


def _dispatch_continuous(
    mode_manager, raw_action, landmarks, hand_present,
    mouse_controller, drawing_engine, air_keyboard,
):
    if mode_manager.is_mouse():
        if hand_present:
            mouse_controller.update_cursor(landmarks)
        mouse_controller.set_dragging(raw_action == "DRAG_HOLD")

    elif mode_manager.is_drawing():
        drawing_engine.trace(raw_action == "DRAW", landmarks)
        if raw_action == "ERASE" and hand_present:
            drawing_engine.erase(landmarks)

    elif mode_manager.is_keyboard():
        air_keyboard.trace(raw_action == "WRITE", landmarks)
