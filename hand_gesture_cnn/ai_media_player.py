import sys
import torch
import cv2
import joblib
import torchvision.transforms.v2.functional as F
import numpy as np
from time import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QThread, pyqtSignal

from lib.nn import SimpleCNNv2
from media_player import start_video_player

# --- Configurations ---
CATEGORIES = [
    "Palm", "L-Shape", "Fist", "Fist Moved", "Thumb",
    "Index Finger", "OK Sign", "Palm Moved", "C-Shape", "Down"
]
GESTURE_MODEL = {
    0: "CNN Model (Image-based)",
    1: "SVM Model (Landmark-based)"
}
MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/cnn_gesture_model_new.pth"
HAND_LANDMARKER_MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/hand_landmarker.task"
SVM_MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/svm_gesture_model.pkl"

base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_MODEL_PATH)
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


# 1. Create a worker thread class for your heavy camera & AI logic
class GestureWorker(QThread):
    # This signal will safely communicate across threads to tell the player to toggle
    trigger_play_pause = pyqtSignal()

    def __init__(self, player):
        super().__init__()
        self.player = player
        self.running = True

    def run(self):
        # Everything inside run() executes in the background thread
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Background Thread active using device: {device}")

        # Load Model
        model = SimpleCNNv2(in_channels=1, num_classes=10)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model = model.to(device).eval()

        # Camera Setup
        camera_index = 0
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"CRITICAL ERROR: Could not open video device at index {camera_index}.")
            return

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        for _ in range(5):
            cap.read()

        previous_gesture = None
        time_threshold = 1.0  
        last_gesture_time = 0

        # --- The while True loop now lives happily in the background ---
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            gesture_model_id = self.player.get_gesture_model_id()

            if gesture_model_id == 0:  # Only process if the selected model is CNN
                h, w, _ = frame.shape
                box_size = 300
                x1, y1 = (w - box_size) // 2, (h - box_size) // 2
                x2, y2 = x1 + box_size, y1 + box_size
                roi = frame[y1:y2, x1:x2]

                # Pipeline
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                img_tensor = torch.from_numpy(binary_roi).unsqueeze(0).to(torch.float32) 
                img_tensor = img_tensor.unsqueeze(0).to(device) 
                img_tensor = F.resize(img_tensor, [64, 64]) / 255.0

                # Inference
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    
                    predicted_class = CATEGORIES[predicted_idx.item()]
                    confidence_score = confidence.item() * 100
            else:
                # Tasks API requires timestamp in milliseconds
                frame_timestamp_ms = int(time() * 1000)
                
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
                        predicted_class = CATEGORIES[int(prediction)]

                        # Safely attempt to pull structural probability data if supported
                        try:
                            probabilities = svm_model.predict_proba([flattened_features])[0]
                            confidence_score = np.max(probabilities) * 100
                        except (AttributeError, NotImplementedError):
                            confidence_score = 0.0

            current_time = time()
            
            # Gesture Checking Logic
            if confidence_score > 80 and (current_time - last_gesture_time > time_threshold):
                if predicted_class in ["L-Shape", "Thumb"] and previous_gesture != predicted_class:
                    print(f"{GESTURE_MODEL[gesture_model_id]}: Gesture Detected: {predicted_class} -> Sending Play/Pause Command!")
                    
                    # EMIT SIGNAL TO MAIN THREAD safely
                    self.trigger_play_pause.emit()
                    
                    last_gesture_time = current_time
                    previous_gesture = predicted_class

            if predicted_class != previous_gesture and confidence_score > 80:
                previous_gesture = predicted_class

        # Cleanup hardware when running loop terminates
        cap.release()
        print("Camera hardware released safely.")

    def stop(self):
        self.running = False
        self.wait()


def main():
    # Setup global app instance
    app, player = start_video_player()

    # 2. Instantiate and connect the background worker
    worker = GestureWorker(player)
    
    # Securely connect the background signal to the media player's main thread function
    worker.trigger_play_pause.connect(player.play_pause_video)
    
    # 3. Start the background loop
    worker.start()

    # Ensure thread closes gracefully if the player GUI window is closed
    app.aboutToQuit.connect(worker.stop)

    # 4. Start the main event processing loop
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()