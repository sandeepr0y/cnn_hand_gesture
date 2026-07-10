import cv2
import mediapipe as mp
from mediapipe.tasks import python
import pyautogui
import numpy as np
from time import time
import math

# Get screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
pyautogui.FAILSAFE = True 


class AirMouse(object):

    # Hand skeleton mapping
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),           # Index
        (9, 10), (10, 11), (11, 12),              # Middle
        (13, 14), (14, 15), (15, 16),             # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),    # Pinky
        (5, 9), (9, 13), (13, 17)                 # Palm base
    ]

    def __init__(self, hand_landmarker_model_path):
        base_options = python.BaseOptions(model_asset_path=hand_landmarker_model_path)
        options = python.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            running_mode=python.vision.RunningMode.VIDEO
        )
        self.detector = python.vision.HandLandmarker.create_from_options(options)
        self.is_clicking = False
        
        # Instance state tracking variables
        self.prev_x = 0
        self.prev_y = 0
        self.smoothing_factor = 0.25 
        self.PAD_X, self.PAD_Y = 120, 90
        self.SENSITIVITY_BOOST = 1.25  
        self.CLICK_THRESHOLD = 30
    
    def track_hand(self, frame: np.ndarray):
        # DYNAMIC DIMENSION EXTRACTION:
        # NumPy shape unpacks as (height, width, channels)
        frame_height, frame_width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms = int(time() * 1000)
        
        results = self.detector.detect_for_video(mp_image, frame_timestamp_ms)

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            
            # Convert landmarks to pixel positions using dynamic measurements
            points = []
            for lm in hand_landmarks:
                px_x = int(lm.x * frame_width)
                px_y = int(lm.y * frame_height)
                points.append((px_x, px_y))

            # Draw Hand Skeleton
            for start_idx, end_idx in self.HAND_CONNECTIONS:
                if start_idx < len(points) and end_idx < len(points):
                    cv2.line(frame, points[start_idx], points[end_idx], (255, 255, 255), 1)
            for pt in points:
                cv2.circle(frame, pt, 4, (0, 0, 255), cv2.FILLED)

            # 1. PROCESS WRIST MOVEMENT (Index 0)
            wrist_x, wrist_y = points[0]
            
            # Base mapping from camera grid to desktop screen resolution
            base_screen_x = np.interp(wrist_x, (self.PAD_X, frame_width - self.PAD_X), (0, SCREEN_WIDTH))
            base_screen_y = np.interp(wrist_y, (self.PAD_Y, frame_height - self.PAD_Y), (0, SCREEN_HEIGHT))
            
            # Amplify movement from the center of the monitor
            screen_center_x = SCREEN_WIDTH / 2
            screen_center_y = SCREEN_HEIGHT / 2
            
            screen_x = screen_center_x + (base_screen_x - screen_center_x) * self.SENSITIVITY_BOOST
            screen_y = screen_center_y + (base_screen_y - screen_center_y) * self.SENSITIVITY_BOOST
            
            screen_x = np.clip(screen_x, 0, SCREEN_WIDTH - 1)
            screen_y = np.clip(screen_y, 0, SCREEN_HEIGHT - 1)
            
            # Apply Smoothing using instance variables
            curr_x = self.prev_x + (screen_x - self.prev_x) * self.smoothing_factor
            curr_y = self.prev_y + (screen_y - self.prev_y) * self.smoothing_factor
            
            pyautogui.moveTo(int(curr_x), int(curr_y))
            self.prev_x, self.prev_y = curr_x, curr_y
            cv2.circle(frame, (wrist_x, wrist_y), 10, (0, 255, 0), cv2.FILLED)

            # 2. PROCESS GESTURE CLICKING
            thumb_tip = points[4]
            index_tip = points[8]
            
            distance = math.sqrt((thumb_tip[0] - index_tip[0])**2 + (thumb_tip[1] - index_tip[1])**2)
            
            click_color = (0, 255, 255) if distance > self.CLICK_THRESHOLD else (0, 0, 255)
            cv2.line(frame, thumb_tip, index_tip, click_color, 2)

            if distance < self.CLICK_THRESHOLD:
                if not self.is_clicking:
                    pyautogui.mouseDown()
                    self.is_clicking = True
            else:
                if self.is_clicking:
                    pyautogui.mouseUp()
                    self.is_clicking = False