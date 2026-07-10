import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import joblib

# --- CONFIGURATION ---
MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/hand_landmarker.task"
SVM_MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/svm_gesture_model.pkl"

# --- MEDIAPIPE TASKS INITIALIZATION ---
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,  # Optimized for processing camera streams
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

svm_model = joblib.load(SVM_MODEL_PATH)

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

# --- MAIN ENGINE ---
cap = cv2.VideoCapture(0)

# Force MJPEG compression format to prevent 'select() timeout' errors over the virtual bridge
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

# Lower resolution to 640x480 to minimize data transit load across WSL
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while cap.isOpened():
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
    
    # Process tracked landmarks if present
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Draw tracking points
            draw_landmarks_simple(frame, hand_landmarks)

            flattened_features = preprocess_landmarks(hand_landmarks)

            prediction = svm_model.predict([flattened_features])[0]

            # Safely attempt to pull structural probability data if supported
            try:
                probabilities = svm_model.predict_proba([flattened_features])[0]
                confidence = np.max(probabilities) * 100
                display_text = f"Gesture ID: {int(prediction)} ({confidence:.1f}%)"
            except (AttributeError, NotImplementedError):
                # Fallback if the underlying model structure does not calculate probability metrics
                display_text = f"Gesture ID: {int(prediction)}"

            # Render the prediction string onto the screen surface
            cv2.putText(frame, display_text, (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3, cv2.LINE_AA)
            
            cv2.imshow('Real-Time Gesture Classifier', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
detector.close()
