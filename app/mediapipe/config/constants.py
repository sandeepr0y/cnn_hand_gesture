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
# Gesture Taxonomy -- 19-gesture vocabulary, retrained from scratch
# 2026-07 (see app/mediapipe/dataset_tools/register_gestures.py).
#
# Gesture IDs 10-14 are frozen mode-activation gestures.
#
# Gesture IDs 0-9 are base interaction poses whose *meaning* depends on
# the active mode -- the same physical pose id is deliberately reused
# across modes' tables below, each mode independently reinterpreting it.
# Gesture IDs 15-18 are new poses trained specifically for Mouse mode's
# click/drag actions (not reused elsewhere). Pose names (for training
# reference, see GESTURE_GUIDE.txt):
#   0 Palm   1 L-Shape   2 Fist   3 Fist Moved   4 Thumb   5 Index
#   6 OK   7 Palm Moved   8 C-Shape   9 Down
#   15 Left Click   16 Right Click   17 Double Click   18 Drag Hold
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
        0: "SCROLL_UP",       # Palm
        9: "SCROLL_DOWN",     # Down
        15: "LEFT_CLICK",     # Left Click (newly trained)
        16: "RIGHT_CLICK",    # Right Click (newly trained)
        17: "DOUBLE_CLICK",   # Double Click (newly trained)
        18: "DRAG_HOLD",      # Drag Hold (newly trained; hold to drag, release to drop)
        # No entry for "MOVE" -- cursor tracking is continuous while
        # mode == MOUSE, not gated by any specific gesture id.
    },
    MODE_DRAWING: {
        5: "DRAW",             # Index
        0: "ERASE",            # Palm
        1: "SAVE_CANVAS",      # L-Shape
        2: "CLEAR_CANVAS",     # Fist
    },
    MODE_KEYBOARD: {
        5: "WRITE",            # Index
        7: "BACKSPACE",        # Palm Moved
        2: "REDO",             # Fist
        0: "ENTER",            # Palm
    },
    MODE_VOICE: {
        0: "STOP_LISTENING",  # Palm -- stops recording & submits to LLM
        # No START_LISTENING entry -- listening starts automatically on
        # mode entry, and again via ACTIVATE_VOICE re-triggered while
        # already in MODE_VOICE (see core/mode_manager.py).
    },
}
