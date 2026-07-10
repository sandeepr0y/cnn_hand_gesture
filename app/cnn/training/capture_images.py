import cv2
import os
import sys
import time

SAVE_DIR = "/home/sandeep/my_workspace/capsstone_project/image_capture/"
MAX_PHOTOS = 200
CAPTURE_INTERVAL_SEC = 0.6
window_name = "Gesture Image Capture"

# Button geometry: (x1, y1, x2, y2)
START_BTN = (10, 10, 120, 50)
PAUSE_BTN = (140, 10, 280, 50)

state = "idle"  # idle -> running <-> paused -> done
count = 0
last_capture_time = 0.0


def point_in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def on_mouse(event, x, y, flags, param):
    global state, count, last_capture_time

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if point_in_rect(x, y, START_BTN) and state in ("idle", "done"):
        state = "running"
        count = 0
        last_capture_time = time.time()
    elif point_in_rect(x, y, PAUSE_BTN) and state in ("running", "paused"):
        state = "paused" if state == "running" else "running"
        last_capture_time = time.time()


def draw_button(frame, rect, label, active):
    x1, y1, x2, y2 = rect
    color = (0, 160, 0) if active else (90, 90, 90)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    text_x = x1 + (x2 - x1 - text_size[0]) // 2
    text_y = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    global state, count, last_capture_time

    os.makedirs(SAVE_DIR, exist_ok=True)

    camera_index = 0
    print(f"Initializing webcam stream on index {camera_index}...")
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"CRITICAL ERROR: Could not open video device at index {camera_index}.")
        print("Please check if your usbipd connection is still 'Attached'.")
        sys.exit(1)

    # Force MJPEG compression format to prevent 'select() timeout' errors over the virtual bridge
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    # Lower resolution to 640x480 to minimize data transit load across WSL
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Camera connected successfully! Reading initial buffer stream...")

    # Warm up: Skip the first few frames to flush out stale driver blocks
    for _ in range(5):
        cap.read()

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Click START to begin capturing, PAUSE/RESUME to toggle. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("\nError: Frame buffer read timeout or drop detected.")
            break

        frame = cv2.flip(frame, 1)

        if state == "running" and time.time() - last_capture_time >= CAPTURE_INTERVAL_SEC:
            count += 1
            img_path = os.path.join(SAVE_DIR, f"img_{count:04d}.jpg")
            cv2.imwrite(img_path, frame)
            last_capture_time = time.time()
            if count >= MAX_PHOTOS:
                state = "done"

        draw_button(frame, START_BTN, "START", state in ("idle", "done"))
        pause_label = "PAUSE" if state == "running" else "RESUME"
        draw_button(frame, PAUSE_BTN, pause_label, state in ("running", "paused"))

        status_text = f"{state.upper()}  {count}/{MAX_PHOTOS}"
        cv2.putText(frame, status_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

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

    cap.release()
    cv2.destroyAllWindows()
    print(f"Video interface released. Captured {count} image(s) to '{SAVE_DIR}'.")


if __name__ == "__main__":
    main()
