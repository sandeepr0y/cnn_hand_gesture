import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.config.config import HAND_LANDMARK_MODEL, HAND_GESTURES_DATASET

# --- Configuration ---
CSV_FILE_NAME = HAND_GESTURES_DATASET
MODEL_PATH = HAND_LANDMARK_MODEL
MAX_SAMPLES_PER_GESTURE = 500  # Strict limit per class

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Please download '{MODEL_PATH}' and place it in this directory before running.")

# --- Initialize or Read Existing Dataset Counts ---
gesture_counts = Counter()

if os.path.exists(CSV_FILE_NAME):
    # Read existing file to resume counts if you restart the script
    with open(CSV_FILE_NAME, mode='r') as f:
        reader = csv.reader(f)
        header = next(reader, None) # Skip header
        for row in reader:
            if row:
                gesture_counts[int(row[-1])] += 1
else:
    # Create CSV file with headers if it doesn't exist
    headers = []
    for i in range(21):
        headers.extend([f"x{i}", f"y{i}", f"z{i}"])
    headers.append("Gesture_ID")
    with open(CSV_FILE_NAME, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

# --- MediaPipe Tasks Initialization ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

def normalize_landmarks(landmark_list):
    """Translates origin to wrist (0) and normalizes scale based on landmark 0 to 9."""
    landmarks = np.array([[lm.x, lm.y, lm.z] for lm in landmark_list])
    wrist = landmarks[0]
    translated = landmarks - wrist
    scale_factor = np.linalg.norm(translated[9])
    
    if scale_factor == 0:
        scale_factor = 1e-6
        
    return (translated / scale_factor).flatten()

def draw_landmarks(frame, landmark_list):
    """Utility to draw hand points manually."""
    h, w, _ = frame.shape
    for lm in landmark_list:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

# --- Webcam Loop ---
cap = cv2.VideoCapture(0)
print("Pipeline started with a 500-count sample limit per gesture!")
print("Hold down a number key (0-9) to save data. Press 'q' to quit.")

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Run detection
        detection_result = landmarker.detect(mp_image)
        
        key = cv2.waitKey(1) & 0xFF
        current_gesture_id = int(chr(key)) if ord('0') <= key <= ord('9') else None
        if key == ord('q'):
            break

        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            draw_landmarks(frame, hand_landmarks)
            
            processed_row = normalize_landmarks(hand_landmarks)
            
            if current_gesture_id is not None:
                current_count = gesture_counts[current_gesture_id]
                
                # Check if limit has already been reached
                if current_count < MAX_SAMPLES_PER_GESTURE:
                    full_row = list(processed_row) + [current_gesture_id]
                    with open(CSV_FILE_NAME, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(full_row)
                    
                    # Increment the counter
                    gesture_counts[current_gesture_id] += 1
                    
                    # Green alert text: Recording active
                    status_text = f"SAVING GESTURE {current_gesture_id}: {gesture_counts[current_gesture_id]}/{MAX_SAMPLES_PER_GESTURE}"
                    cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    # Red alert text: Limit reached
                    status_text = f"GESTURE {current_gesture_id} FULL ({MAX_SAMPLES_PER_GESTURE}/500)!"
                    cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Show permanent dashboard overlay on the top right corner for quick status checks
        y_offset = 30
        cv2.putText(frame, "Data Dashboard:", (450, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for g_id in range(10):
            if gesture_counts[g_id] > 0:
                y_offset += 20
                color = (0, 0, 255) if gesture_counts[g_id] >= MAX_SAMPLES_PER_GESTURE else (255, 255, 255)
                cv2.putText(frame, f"G{g_id}: {gesture_counts[g_id]}/500", (450, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow('Gesture Data Collector', frame)

cap.release()
cv2.destroyAllWindows()
print("Collection paused/finished.")