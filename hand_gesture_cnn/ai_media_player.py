import os
import sys
import torch
import cv2
import pyautogui
import torchvision.transforms.v2.functional as F
from time import time
from dotenv import load_dotenv

from PyQt5.QtCore import QThread, pyqtSignal

from lib.nn import SimpleCNNv2
from lib.mediapipe import HandGesture, AirMouse

load_dotenv()

# --- Configurations ---
CATEGORIES = [
    "Palm", "L-Shape", "Fist", "Fist Moved", "Thumb",
    "Index Finger", "OK Sign", "Palm Moved", "C-Shape", "Down"
]
GESTURE_MODEL = {
    0: "CNN Model (Image-based)",
    1: "SVM Model (Landmark-based)",
    2: "AirMouse Model (Landmark-based)"
}

REQUIRED_ENV_VARS = ["MODEL_PATH", "HAND_LANDMARKER_MODEL_PATH", "SVM_MODEL_PATH"]
missing_vars = [var for var in REQUIRED_ENV_VARS if not os.environ.get(var)]
if missing_vars:
    raise RuntimeError(
        f"Missing required environment variable(s): {', '.join(missing_vars)}. "
        "Copy .env.example to .env and fill in the paths."
    )

MODEL_PATH = os.environ["MODEL_PATH"]
HAND_LANDMARKER_MODEL_PATH = os.environ["HAND_LANDMARKER_MODEL_PATH"]
SVM_MODEL_PATH = os.environ["SVM_MODEL_PATH"]
vlc_path = os.environ.get("VLC_PATH", r"C:\Program Files\VideoLAN\VLC")

if os.path.exists(vlc_path):
    os.add_dll_directory(vlc_path)
    # Also add to PATH just to be safe for older backend behaviors
    os.environ['PATH'] = vlc_path + os.pathsep + os.environ['PATH']

from media_player import start_video_player


# 1. Create a worker thread class for your heavy camera & AI logic
class GestureWorker(QThread):
    # This signal will safely communicate across threads to tell the player to toggle
    trigger_play_pause = pyqtSignal()

    def __init__(self, player):
        super().__init__()
        self.player = player
        self.running = True
        self.mp_hg = None
        self.mp_am = None

    def run(self):
        # Everything inside run() executes in the background thread
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Background Thread active using device: {device}")

        # Load Model
        model = SimpleCNNv2(in_channels=1, num_classes=10)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model = model.to(device).eval()

        self.mp_hg = HandGesture(HAND_LANDMARKER_MODEL_PATH, SVM_MODEL_PATH)
        self.mp_am = AirMouse(HAND_LANDMARKER_MODEL_PATH)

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

        predicted_class = None
        confidence_score = 0.0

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
            elif gesture_model_id == 1:
                # MediaPipe Hand Gesture (SVM)
                prediction, confidence_score = self.mp_hg.predict_gesture(frame)
                predicted_class = CATEGORIES[int(prediction)] if prediction is not None else None
            else:
                # MediaPipe AirMouse (Landmark-based)
                self.mp_am.track_hand(frame)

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
        self.mp_hg.detector.close()
        self.mp_am.detector.close()
        if self.mp_am.is_clicking:
            pyautogui.mouseUp()
        print("Camera hardware released safely.")

    def stop(self):
        self.running = False
        self.wait()


def main():
    app, player = start_video_player()
    worker = GestureWorker(player)
    worker.trigger_play_pause.connect(player.play_pause_video)
    worker.start()

    # Ensure thread closes gracefully if the player GUI window is closed
    app.aboutToQuit.connect(worker.stop)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()