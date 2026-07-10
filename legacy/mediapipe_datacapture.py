import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import time
import os

# --- CONFIGURATION ---
GESTURE_ID = 3  # Change this for each gesture you collect
TARGET_SAMPLES = 300
CSV_FILE = "hand_gestures_dataset.csv"
COLLECTION_INTERVAL = 0.5  # seconds
MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/hand_landmarker.task"  # Path to your downloaded asset

# --- MEDIAPIPE TASKS INITIALIZATION ---
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,  # Optimized for processing camera streams
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# --- STATE VARIABLES ---
is_collecting = False
samples_saved = 0
last_sample_time = 0

# --- PREPROCESSING FUNCTION ---
def preprocess_landmarks(landmarks):
    """
    Accepts landmarks list from Tasks API and normalizes them.
    Translates origin to wrist (0) and normalizes scale by distance to landmark 9.
    Returns a flattened 1D array of 63 elements.
    """
    # Tasks API uses objects, extract raw float values
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    
    # 1. Translate origin to wrist (landmark 0)
    wrist = coords[0]
    translated_landmarks = coords - wrist
    
    # 2. Calculate scaling factor (distance from wrist to middle finger base)
    scaling_distance = np.linalg.norm(translated_landmarks[9])
    if scaling_distance == 0:
        scaling_distance = 1e-6
        
    # 3. Scale and flatten
    normalized_landmarks = translated_landmarks / scaling_distance
    return normalized_landmarks.flatten()

# --- OPTIONAL: SIMPLE DRAWER FOR VISUAL FEEDBACK ---
def draw_landmarks_simple(frame, landmarks):
    h, w, _ = frame.shape
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

# --- BUTTON CLICK HANDLER (OpenCV Mouse Callback) ---
start_btn = (20, 20, 140, 60)
pause_btn = (160, 20, 280, 60)

def mouse_callback(event, x, y, flags, param):
    global is_collecting
    if event == cv2.EVENT_LBUTTONDOWN:
        if start_btn[0] <= x <= start_btn[2] and start_btn[1] <= y <= start_btn[3]:
            is_collecting = True
        elif pause_btn[0] <= x <= pause_btn[2] and pause_btn[1] <= y <= pause_btn[3]:
            is_collecting = False

# --- MAIN ENGINE ---
cap = cv2.VideoCapture(0)
cv2.namedWindow("Hand Data Collector")
cv2.setMouseCallback("Hand Data Collector", mouse_callback)

# Force MJPEG compression format to prevent 'select() timeout' errors over the virtual bridge
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

# Lower resolution to 640x480 to minimize data transit load across WSL
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print(f"Ready to collect data for Gesture ID: {GESTURE_ID}")
print("Click 'START' on the window to begin...")

while cap.isOpened() and samples_saved < TARGET_SAMPLES:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    # Tasks API requires timestamp in milliseconds
    frame_timestamp_ms = int(time.time() * 1000)
    
    # Convert BGR to RGB and map to MediaPipe's custom Image container
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Run Inference
    detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
    current_time = time.time()
    
    # Process tracked landmarks if present
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Draw tracking points
            draw_landmarks_simple(frame, hand_landmarks)
            
            # Check constraints: Am I collecting? Has 0.5s passed?
            if is_collecting and (current_time - last_sample_time >= COLLECTION_INTERVAL):
                # 1. Preprocess and Extract Features
                flattened_features = preprocess_landmarks(hand_landmarks)
                
                # 2. Append Gesture ID
                row_data = list(flattened_features) + [GESTURE_ID]
                
                # 3. Write directly to file
                df = pd.DataFrame([row_data])
                header_condition = not os.path.exists(CSV_FILE)
                df.to_csv(CSV_FILE, mode='a', index=False, header=header_condition)
                
                # Bookkeeping updates
                samples_saved += 1
                last_sample_time = current_time
                print(f"Saved sample {samples_saved}/{TARGET_SAMPLES}")

    # --- DRAW THE UI CONTROLS ---
    start_color = (0, 200, 0) if is_collecting else (100, 100, 100)
    cv2.rectangle(frame, (start_btn[0], start_btn[1]), (start_btn[2], start_btn[3]), start_color, -1)
    cv2.putText(frame, "START" if not is_collecting else "RUNNING", (40, 47), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    pause_color = (100, 100, 100) if is_collecting else (0, 0, 200)
    cv2.rectangle(frame, (pause_btn[0], pause_btn[1]), (pause_btn[2], pause_btn[3]), pause_color, -1)
    cv2.putText(frame, "PAUSE", (195, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    status_text = f"Status: {'COLLECTING' if is_collecting else 'PAUSED'}"
    cv2.putText(frame, status_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, f"Samples: {samples_saved}/{TARGET_SAMPLES}", (20, 130), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow("Hand Data Collector", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Collection aborted early by user.")
        break

cap.release()
cv2.destroyAllWindows()
detector.close()

if samples_saved >= TARGET_SAMPLES:
    print(f"\nSuccess! Gathered all {TARGET_SAMPLES} samples into '{CSV_FILE}'.")