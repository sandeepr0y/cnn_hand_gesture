import cv2
import mediapipe as mp
from mediapipe.tasks import python
import pyautogui
import numpy as np
from time import time
import math

HAND_LANDMARKER_MODEL_PATH = r"C:\Users\showe\OneDrive\Documents\my_workspace\capstone-handgesture\models\hand_landmarker.task"

# Initialize modern MediaPipe Hands Tasks
base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL_PATH)
options = python.vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    running_mode=python.vision.RunningMode.VIDEO
)
detector = python.vision.HandLandmarker.create_from_options(options)

# Hand skeleton mapping
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
    (9, 10), (10, 11), (11, 12),              # Middle
    (13, 14), (14, 15), (15, 16),             # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),    # Pinky
    (5, 9), (9, 13), (13, 17)                 # Palm base
]

# Get screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
pyautogui.FAILSAFE = True 

# Webcam setup
cap = cv2.VideoCapture(0)
FRAME_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
FRAME_HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Smoothing variables
prev_x, prev_y = 0, 0
smoothing_factor = 0.25 
PAD_X, PAD_Y = 120, 90

# --- SENSITIVITY CONFIGURATION ---
SENSITIVITY_BOOST = 1.25  # 25% sensitivity increase
# ---------------------------------

# State tracking for clicking mechanics
is_clicking = False
CLICK_THRESHOLD = 30  

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    frame_timestamp_ms = int(time() * 1000)
    
    results = detector.detect_for_video(mp_image, frame_timestamp_ms)

    if results.hand_landmarks:
        hand_landmarks = results.hand_landmarks[0]
        
        # Convert landmarks to pixel positions
        points = []
        for lm in hand_landmarks:
            px_x = int(lm.x * FRAME_WIDTH)
            px_y = int(lm.y * FRAME_HEIGHT)
            points.append((px_x, px_y))

        # Draw Hand Skeleton
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(frame, points[start_idx], points[end_idx], (255, 255, 255), 1)
        for pt in points:
            cv2.circle(frame, pt, 4, (0, 0, 255), cv2.FILLED)

        # 1. PROCESS WRIST MOVEMENT (Index 0) WITH INCREASED SENSITIVITY
        wrist_x, wrist_y = points[0]
        
        # Base mapping from camera grid to desktop screen resolution
        base_screen_x = np.interp(wrist_x, (PAD_X, FRAME_WIDTH - PAD_X), (0, SCREEN_WIDTH))
        base_screen_y = np.interp(wrist_y, (PAD_Y, FRAME_HEIGHT - PAD_Y), (0, SCREEN_HEIGHT))
        
        # Amplify movement from the center of the monitor to increase sensitivity cleanly
        screen_center_x = SCREEN_WIDTH / 2
        screen_center_y = SCREEN_HEIGHT / 2
        
        screen_x = screen_center_x + (base_screen_x - screen_center_x) * SENSITIVITY_BOOST
        screen_y = screen_center_y + (base_screen_y - screen_center_y) * SENSITIVITY_BOOST
        
        # Keep values constrained to actual monitor viewport edges
        screen_x = np.clip(screen_x, 0, SCREEN_WIDTH - 1)
        screen_y = np.clip(screen_y, 0, SCREEN_HEIGHT - 1)
        
        # Apply Smoothing (Lerp formula)
        curr_x = prev_x + (screen_x - prev_x) * smoothing_factor
        curr_y = prev_y + (screen_y - prev_y) * smoothing_factor
        
        pyautogui.moveTo(int(curr_x), int(curr_y))
        prev_x, prev_y = curr_x, curr_y
        cv2.circle(frame, (wrist_x, wrist_y), 10, (0, 255, 0), cv2.FILLED)

        # 2. PROCESS GESTURE CLICKING
        thumb_tip = points[4]
        index_tip = points[8]
        
        distance = math.sqrt((thumb_tip[0] - index_tip[0])**2 + (thumb_tip[1] - index_tip[1])**2)
        
        click_color = (0, 255, 255) if distance > CLICK_THRESHOLD else (0, 0, 255)
        cv2.line(frame, thumb_tip, index_tip, click_color, 2)

        if distance < CLICK_THRESHOLD:
            if not is_clicking:
                pyautogui.mouseDown()
                is_clicking = True
        else:
            if is_clicking:
                pyautogui.mouseUp()
                is_clicking = False

    # Draw interaction window bounds
    cv2.rectangle(frame, (PAD_X, PAD_Y), (FRAME_WIDTH - PAD_X, FRAME_HEIGHT - PAD_Y), (255, 0, 0), 2)
    
    # Display state text on screen
    status_text = "Status: HOLDING/CLICK" if is_clicking else "Status: Moving"
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if not is_clicking else (0, 0, 255), 2)

    cv2.imshow('Wrist Mouse Controller with Click', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if is_clicking:
    pyautogui.mouseUp()

detector.close()
cap.release()
cv2.destroyAllWindows()