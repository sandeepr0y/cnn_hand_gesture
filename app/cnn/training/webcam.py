import cv2
import os
import sys
import torch
import torchvision.transforms.v2.functional as F
import numpy as np

# Allow running this script directly (`python app/cnn/training/webcam.py`) by
# putting the repo root on sys.path so the `app` package resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.cnn.nn import SimpleCNNv2


# Map your category indices back to readable human text strings
CATEGORIES = [
    "Palm", "L-Shape", "Fist", "Fist Moved", "Thumb",
    "Index Finger", "OK Sign", "Palm Moved", "C-Shape", "Down"
]
# MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/simple_cnn_v2_gesture_model.pth"
MODEL_PATH = "/home/sandeep/my_workspace/capsstone_project/models/cnn_gesture_model_new.pth"
window_name = "WSLg Real-Time Gesture Feed Test"


def main():
    # Check for GPU (highly recommended for real-time video flow)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Reconstruct the model architecture and load the weights
    model = SimpleCNNv2(in_channels=1, num_classes=10)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()  # CRITICAL: Lock dropout and batch norm layers
    print("Model loaded successfully!")

    # Index 0 is your active hardware device interface
    camera_index = 0
    
    print(f"Initializing webcam stream on index {camera_index}...")

    # Create a named window first so we can attach a trackbar to it
    cv2.namedWindow(window_name)
    cap = cv2.VideoCapture(camera_index)

    # Create the trackbar (Starts at 100, max value 255)
    cv2.createTrackbar("Threshold", window_name, 100, 255, lambda x: None)

    if not cap.isOpened():
        print(f"CRITICAL ERROR: Could not open video device at index {camera_index}.")
        print("Please check if your usbipd connection is still 'Attached'.")
        sys.exit(1)
    
    print("Webcam started. Press 'q' to quit.")

    # Force MJPEG compression format to prevent 'select() timeout' errors over the virtual bridge
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    # Lower resolution to 640x480 to minimize data transit load across WSL
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Camera connected successfully! Reading initial buffer stream...")
    
    # Warm up: Skip the first few frames to flush out stale driver blocks
    for _ in range(5):
        cap.read()

    print("Starting video loop. Press 'q' inside the video window to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("\nError: Frame buffer read timeout or drop detected.")
            break

        # Flip the frame horizontally for a natural mirror effect
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Define a Region of Interest (ROI) - a square bounding box for the hand
        # This matches the dataset structure where the hand fills the frame
        box_size = 300
        x1, y1 = (w - box_size) // 2, (h - box_size) // 2
        x2, y2 = x1 + box_size, y1 + box_size

        # Extract the hand bounding box from the frame
        roi = frame[y1:y2, x1:x2]

        # --- PIPELINE RESUBMISSION (Matches training exactly!) ---
        # Step A: Grayscale
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Read the CURRENT value of the slider in real-time
        current_thresh = cv2.getTrackbarPos("Threshold", window_name)
        
        # Step B: Otsu's Thresholding (Creates the stark black & white silhouette)
        _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # _, binary_roi = cv2.threshold(gray_roi, current_thresh, 255, cv2.THRESH_BINARY)
        
        # Step C: PyTorch Tensor conversion
        img_tensor = torch.from_numpy(binary_roi).unsqueeze(0).to(torch.float32) # Shape: (1, H, W)
        img_tensor = img_tensor.unsqueeze(0) # Shape: (1, 1, H, W)

        # Step D: GPU Resize & Normalization
        img_tensor = img_tensor.to(device)
        img_tensor = F.resize(img_tensor, [64, 64]) / 255.0

        # Model Inference
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            
            predicted_class = CATEGORIES[predicted_idx.item()]
            confidence_score = confidence.item() * 100
        
        # UI Render Layer (Draw bounding boxes and prediction strings)
        # Draw the central hand bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Display the binary frame window so you can see exactly what the AI sees
        cv2.imshow("What the AI Sees (Otsu Binary)", binary_roi)

        # Render label overlay texts
        text = f"Gesture: {predicted_class} ({confidence_score:.1f}%)"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display the live feed onto your Windows desktop via WSLg
        cv2.imshow(window_name, frame)

        # waitKey processes all pending GUI events, including the window close button click.
        # It must run before getWindowProperty so the close event is registered first.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting stream gracefully...")
            break

        # Qt backend destroys the window synchronously on close (inside waitKey above),
        # so getWindowProperty throws cv2.error instead of returning < 1.
        # Catching the exception covers Qt; the < 1 check covers GTK/Win32.
        try:
            visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = -1

        if visible < 1:
            print("\nWindow close button clicked. Exiting gracefully...")
            break

    # Clean up hardware resources and close active GUI windows
    cap.release()
    cv2.destroyAllWindows()
    print("Video interface released.")

if __name__ == "__main__":
    main()