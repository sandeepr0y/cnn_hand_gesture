import cv2
import joblib
import numpy as np
from time import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandGesture(object):

    def __init__(self, hand_landmarker_model_path, svm_model_path):
        base_options = python.BaseOptions(model_asset_path=hand_landmarker_model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,  # Optimized for processing camera streams
            num_hands=1
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.svm_model = joblib.load(svm_model_path)

    # --- PREPROCESSING FUNCTION ---
    def preprocess_landmarks(self, landmarks):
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

    def predict_gesture(self, frame: np.ndarray) -> tuple:
        frame_timestamp_ms = int(time() * 1000)
        prediction, confidence_score = None, 0.0
                    
        # Convert BGR to RGB and map to MediaPipe's custom Image container
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Run Inference
        detection_result = self.detector.detect_for_video(mp_image, frame_timestamp_ms)
        
        # Process tracked landmarks if present
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:

                flattened_features = self.preprocess_landmarks(hand_landmarks)

                prediction = self.svm_model.predict([flattened_features])[0]

                # Safely attempt to pull structural probability data if supported
                try:
                    probabilities = self.svm_model.predict_proba([flattened_features])[0]
                    confidence_score = np.max(probabilities) * 100
                except (AttributeError, NotImplementedError):
                    confidence_score = 0.0
        
        return prediction, confidence_score