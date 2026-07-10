"""
paths.py

Every filesystem path used throughout the project.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_FOLDER = os.path.join(PROJECT_ROOT, "models")
HAND_LANDMARK_MODEL = os.path.join(MODEL_FOLDER, "hand_landmarker.task")
SVM_MODEL = os.path.join(MODEL_FOLDER, "svm_gesture_model.pkl")
RF_MODEL = os.path.join(MODEL_FOLDER, "random_forest_gesture_model.pkl")
BEST_MODEL = os.path.join(MODEL_FOLDER, "best_gesture_model.pkl")

DATASET_FOLDER = os.path.join(PROJECT_ROOT, "datasets")
HAND_GESTURES_DATASET = os.path.join(DATASET_FOLDER, "hand_gestures_dataset.csv")
MODE_GESTURES_DATASET = os.path.join(DATASET_FOLDER, "mode_gestures_dataset.csv")
MERGED_DATASET = os.path.join(DATASET_FOLDER, "merged_dataset.csv")

ASSETS_FOLDER = os.path.join(PROJECT_ROOT, "assets")
SAVED_DRAWINGS_FOLDER = os.path.join(ASSETS_FOLDER, "saved_drawings")

LOG_FOLDER = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = os.path.join(LOG_FOLDER, "app.log")

os.makedirs(SAVED_DRAWINGS_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)
