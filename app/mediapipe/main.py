"""
main.py

Application entry point and main runtime loop, per Developer Bible
section 2.9. No other file should be executed directly during normal
runtime.

Owns the camera and the cv2.imshow display loop; the actual detect ->
classify -> mode-dispatch -> draw pipeline lives in runtime.py so it can
also be driven by an external host application (see runtime.py).
"""

import os
import sys
import time

import cv2

# Allow running this script directly (`python app/mediapipe/main.py`) by
# putting the repo root on sys.path so the `app` package resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.mediapipe.config.config import HAND_LOST_TIMEOUT, CONFIDENCE_TOPK
from app.mediapipe.core.camera import Camera
from app.mediapipe.core.detector import HandDetector
from app.mediapipe.core.feature_engineering import FeatureEngineer
from app.mediapipe.core.classifier import GestureClassifier

from app.mediapipe.runtime import build_app, process_frame

from app.mediapipe.utils.logger import get_logger

log = get_logger("main")


def main():
    log.info("Starting AI Human Computer Interaction System")

    camera = Camera()
    detector = HandDetector()
    feature_engineer = FeatureEngineer()
    classifier = GestureClassifier()

    # Warm up the camera so DrawingEngine/AirKeyboard canvases can be sized
    # to the real frame dimensions (may differ slightly from the requested
    # config.FRAME_WIDTH/HEIGHT depending on what the webcam actually
    # supports), before any subsystem is built.
    frame = None
    for _ in range(30):
        frame = camera.read()
        if frame is not None:
            break
        time.sleep(0.05)

    if frame is None:
        log.error("could not read from camera, aborting")
        camera.release()
        detector.close()
        return

    frame_height, frame_width = frame.shape[:2]
    app = build_app(frame_width, frame_height)

    mouse_controller = app["mouse_controller"]

    last_hand_seen = time.time()
    first_iteration = True

    try:
        while True:
            if first_iteration:
                first_iteration = False
            else:
                frame = camera.read()
                if frame is None:
                    log.warning("camera read failed, retrying")
                    continue

            frame, last_hand_seen = process_frame(
                app, detector, feature_engineer, classifier, frame,
                last_hand_seen, CONFIDENCE_TOPK, HAND_LOST_TIMEOUT,
            )

            cv2.imshow("AI Human Computer Interaction System", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        log.info("interrupted by user")
    finally:
        log.info("shutting down")
        mouse_controller.release()
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
