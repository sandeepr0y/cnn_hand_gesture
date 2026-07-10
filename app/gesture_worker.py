import time

import torch
import cv2
import torchvision.transforms.v2.functional as F

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from app.cnn.nn import SimpleCNNv2

# --- Configurations ---
CATEGORIES = [
    "Palm", "L-Shape", "Fist", "Fist Moved", "Thumb",
    "Index Finger", "OK Sign", "Palm Moved", "C-Shape", "Down"
]
GESTURE_MODEL = {
    0: "CNN Model (Image-based)",
    1: "MediaPipe (AI-HCI Engine)",
}


class GestureWorker(QThread):
    # This signal will safely communicate across threads to tell the player to toggle
    trigger_play_pause = pyqtSignal()
    # Emits the AI-HCI engine's processed frame (HUD/landmarks/canvas baked
    # in) so the UI thread can paint it into the preview panel.
    frame_ready = pyqtSignal(QImage)

    def __init__(self, player, model_path):
        super().__init__()
        self.player = player
        self.model_path = model_path
        self.running = True

        # Lazily built the first time MediaPipe mode is selected, so a
        # missing Ollama server / model file never prevents CNN mode from
        # working.
        self.ai_hci_app = None
        self.ai_hci_detector = None
        self.ai_hci_feature_engineer = None
        self.ai_hci_classifier = None
        self.ai_hci_confidence_topk = 3
        self.ai_hci_hand_lost_timeout = 2.0
        self.ai_hci_last_hand_seen = 0.0
        self.ai_hci_load_failed = False
        self._last_mode_id = None

    def _ensure_ai_hci(self, frame_width, frame_height):
        """Build the AI_HCI engine on first use. Returns True if it's
        ready to process frames."""
        if self.ai_hci_app is not None:
            return True
        if self.ai_hci_load_failed:
            return False

        try:
            from app.mediapipe.core.detector import HandDetector
            from app.mediapipe.core.feature_engineering import FeatureEngineer
            from app.mediapipe.core.classifier import GestureClassifier
            from app.mediapipe.config.config import CONFIDENCE_TOPK, HAND_LOST_TIMEOUT
            from app.mediapipe.runtime import build_app

            self.ai_hci_detector = HandDetector()
            self.ai_hci_feature_engineer = FeatureEngineer()
            self.ai_hci_classifier = GestureClassifier()
            self.ai_hci_confidence_topk = CONFIDENCE_TOPK
            self.ai_hci_hand_lost_timeout = HAND_LOST_TIMEOUT
            self.ai_hci_app = build_app(frame_width, frame_height)
            self.ai_hci_last_hand_seen = time.time()
            return True
        except Exception as exc:
            print(f"CRITICAL ERROR: failed to initialize AI-HCI engine: {exc}")
            self.ai_hci_load_failed = True
            return False

    @staticmethod
    def _to_qimage(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        # .copy() so the QImage owns its own buffer -- the numpy array
        # backing `rgb` gets overwritten by the next cap.read() before Qt
        # would otherwise get a chance to paint it.
        return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()

    def run(self):
        # Everything inside run() executes in the background thread
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Background Thread active using device: {device}")

        # Load Model
        model = SimpleCNNv2(in_channels=1, num_classes=10)
        model.load_state_dict(torch.load(self.model_path, map_location=device))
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

        predicted_class = None
        confidence_score = 0.0

        # --- The while True loop now lives happily in the background ---
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            gesture_model_id = self.player.get_gesture_model_id()

            # If the dropdown just switched away from MediaPipe mode,
            # force the AI-HCI engine back to idle so a held drag/stroke/
            # mic stream doesn't get left stuck active.
            if self._last_mode_id == 1 and gesture_model_id != 1 and self.ai_hci_app is not None:
                self.ai_hci_app["mode_manager"].force_idle()
            self._last_mode_id = gesture_model_id

            predicted_class = None
            confidence_score = 0.0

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
                # MediaPipe (full AI-HCI engine: mouse / drawing / air
                # keyboard / voice, switched by the engine's own gesture
                # vocabulary). Drives the OS/canvas/LLM directly -- it
                # never goes through the play/pause debounce below.
                h, w, _ = frame.shape
                if self._ensure_ai_hci(w, h):
                    from app.mediapipe.runtime import process_frame
                    frame, self.ai_hci_last_hand_seen = process_frame(
                        self.ai_hci_app, self.ai_hci_detector,
                        self.ai_hci_feature_engineer, self.ai_hci_classifier,
                        frame, self.ai_hci_last_hand_seen,
                        self.ai_hci_confidence_topk, self.ai_hci_hand_lost_timeout,
                    )
                    self.frame_ready.emit(self._to_qimage(frame))

            current_time = time.time()

            # Gesture Checking Logic (CNN mode only -- predicted_class stays
            # None for MediaPipe mode, so this naturally no-ops there)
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
        if self.ai_hci_app is not None:
            self.ai_hci_app["mode_manager"].force_idle()
            self.ai_hci_detector.close()
        print("Camera hardware released safely.")

    def stop(self):
        self.running = False
        self.wait()
