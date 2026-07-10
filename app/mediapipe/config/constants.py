"""
constants.py

Every tunable value and gesture/mode table used throughout the project.
Nothing here should be hardcoded inside implementation modules instead.
"""

# ==========================================================
# Camera Settings
# ==========================================================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# ==========================================================
# Detection Settings
# ==========================================================

MAX_NUM_HANDS = 1

# ==========================================================
# Gesture Recognition
# ==========================================================

MIN_GESTURE_CONFIDENCE = 0.80
GESTURE_CONFIRMATION_FRAMES = 3
GESTURE_COOLDOWN = 0.30

# ==========================================================
# Mouse Settings
# ==========================================================

CURSOR_SMOOTHING = 0.25
MOUSE_SPEED = 1.0
CURSOR_MARGIN_PERCENT = 15  # percent of frame treated as dead-zone per edge
SCROLL_AMOUNT = 40

# ==========================================================
# Drawing Settings
# ==========================================================

BRUSH_COLOR = (0, 0, 255)
BRUSH_SIZE = 4
ERASER_SIZE = 30

# ==========================================================
# Keyboard / Handwriting Settings
# ==========================================================

WORD_TIMEOUT = 1.5  # seconds of no new stroke points before auto stroke-stop

# ==========================================================
# Model Selection
# ==========================================================

# Which trained model core/classifier.py loads at runtime. One of
# "svm", "rf", "best" (best = whichever of svm/rf won the most recent
# dataset_tools/train_andcompare.py comparison).
ACTIVE_MODEL = "svm"
CONFIDENCE_TOPK = 3

# ==========================================================
# Voice / LLM Settings
# ==========================================================

LLM_MODEL = "gemma2:2b"
VISION_MODEL = "moondream"
LLM_TEMPERATURE = 0.3
WHISPER_MODEL_SIZE = "base"
VOICE_RECORD_SECONDS = 5
VOICE_SAMPLE_RATE = 16000
ENABLE_TTS = True

# ==========================================================
# Mode Timeout / HUD
# ==========================================================

MODE_TIMEOUT = 1.0
HAND_LOST_TIMEOUT = 2.0
HUD_DURATION = 2.0

# ==========================================================
# Mode IDs (interaction modes managed by ModeManager)
# ==========================================================

MODE_NORMAL = "NORMAL"
MODE_MOUSE = "MOUSE"
MODE_DRAWING = "DRAWING"
MODE_KEYBOARD = "KEYBOARD"
MODE_VOICE = "VOICE"

# ==========================================================
# Gesture Taxonomy (Section 7 of the Developer Bible)
#
# Gesture IDs 10-14 are frozen mode-activation gestures matching the
# collected mode_gestures_dataset.csv labels.
#
# Gesture IDs 0-9 are interaction gestures whose *meaning* depends on the
# active mode -- the same physical pose id is deliberately reused across
# modes' tables below, each mode independently reinterpreting it. Pose
# names (for training reference, see GESTURE_GUIDE.txt):
#   0 Palm-A   1 Palm-B   2 L-Shape   3 Fist   4 Fist-Moved   5 Thumb
#   6 Index   7 Point-Down   8 Palm-C   9 C-Shape
# ==========================================================

MODE_ACTIVATION_MAP = {
    10: "ACTIVATE_MOUSE",
    11: "ACTIVATE_DRAWING",
    12: "ACTIVATE_KEYBOARD",
    13: "ACTIVATE_VOICE",
    14: "EXIT_MODE",
}

GESTURE_ACTION_MAP = {
    MODE_MOUSE: {
        1: "SCROLL_UP",       # Palm-B
        4: "LEFT_CLICK",      # Fist-Moved
        5: "RIGHT_CLICK",     # Thumb
        7: "SCROLL_DOWN",     # Point-Down
        8: "DRAG_HOLD",       # Palm-C (hold to drag, release to drop)
        9: "DOUBLE_CLICK",    # C-Shape
        # No entry for id 0 ("MOVE") -- cursor tracking is continuous
        # while mode == MOUSE, not gated by any specific gesture id.
    },
    MODE_DRAWING: {
        0: "ERASE",           # Palm-A
        2: "SAVE_CANVAS",     # L-Shape
        3: "CLEAR_CANVAS",    # Fist
        6: "DRAW",            # Index
    },
    MODE_KEYBOARD: {
        1: "BACKSPACE",       # Palm-B
        2: "FINISH_WORD",     # L-Shape
        3: "SPACE",           # Fist
        6: "WRITE",           # Index
        8: "SUBMIT",          # Palm-C
    },
    MODE_VOICE: {
        0: "STOP_LISTENING",  # Palm-A -- stops recording & submits to LLM
        # No START_LISTENING entry -- listening starts automatically on
        # mode entry, and again via ACTIVATE_VOICE re-triggered while
        # already in MODE_VOICE (see core/mode_manager.py).
    },
}
