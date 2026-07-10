# AI Media Player — Human-Computer Interaction by Hand Gesture

## 1. What this project is

**AI Media Player** is a capstone project that replaces the mouse/keyboard/remote with **hand gestures captured from a webcam** to control a desktop video player. A live camera feed is analyzed frame-by-frame by one of three interchangeable, user-selectable recognition modes:

1. **CNN Hand Gesture Classification** — a CNN trained from scratch on a Kaggle hand-gesture dataset, classifying the raw image of the hand. Currently used gestures: **"L-Shape"** and **"Thumb"**, both mapped to **Play/Pause**.
2. **MediaPipe Hand Gesture (SVM)** — Google's pre-trained MediaPipe HandLandmarker extracts hand skeleton landmarks; an SVM (trained from scratch on landmark data collected for this project) classifies the hand pose from those landmark positions.
3. **MediaPipe Air Mouse** — wrist position (from MediaPipe landmarks) moves the OS mouse cursor; a thumb-index pinch acts as a mouse press/click.

**Entry point (production):** `hand_gesture_cnn/ai_media_player.py`, run inside the `.venv` virtual environment.

---

## 2. Why two virtual environments?

The project deliberately keeps **two separate Python environments**:

| Environment | Used for | Key dependency |
|---|---|---|
| `.venv` (production) | Running the actual AI Media Player app (`ai_media_player.py`) | `opencv-python-headless` |
| `.modeltrain` (training / data collection) | Training the CNN, collecting landmark/image datasets, standalone demo scripts | `opencv-python` (full) |

**Why they can't share one environment:** the production app's GUI is built with **PyQt5**, which owns the Qt event loop and the application's window. OpenCV's *full* package (`opencv-python`) bundles its own GUI backend (`highgui`, typically Qt-based) so that `cv2.imshow()`, `cv2.namedWindow()`, trackbars, and mouse callbacks work. Having **two Qt-based GUI stacks loaded in the same process** (PyQt5's Qt + OpenCV's bundled Qt) causes conflicts — window/event-loop clashes, crashes, or DLL conflicts.

The fix: the production env installs **`opencv-python-headless`**, which strips out `highgui`/GUI bindings entirely (see `requirements.txt`) — so OpenCV is used purely for frame capture and image processing (`cv2.VideoCapture`, `cv2.cvtColor`, `cv2.threshold`, etc.), with **zero GUI code**, and PyQt5 is the only GUI in the process.

The training/data-collection scripts (`capture_images.py`, `mediapipe_datacapture.py`, `mediapipe_test.py`, `mediapipe_track.py`, `webcam.py`) *do* need `cv2.imshow` windows, trackbars, and mouse callbacks for live preview and manual data labeling — and they're run standalone, with no PyQt5 involved — so they use the **full `opencv-python`** package, installed via `requirements-model-train.txt`, inside the separate `.modeltrain` environment.

This is why `.gitignore` explicitly lists both `.venv` and `.modeltrain` — they're two independent, disposable, machine-specific environments, not something to version-control.

---

## 3. High-level architecture (full flow)

```
                        +------------------------------+
                        |   Webcam (OpenCV, MJPEG)      |
                        +---------------+----------------+
                                        | raw BGR frame
                                        v
                     +-------------------------------------+
                     |   GestureWorker (QThread)             |
                     |   ai_media_player.py                  |
                     +---------------+-----------------------+
                                      | gesture_model_id (0/1/2)
                                      | chosen from UI dropdown
              +-----------------------+-------------------------+
              |                       |                         |
              v                       v                         v
   +-------------------+   +----------------------+   +-------------------------+
   | Mode 0: CNN       |   | Mode 1: SVM          |   | Mode 2: AirMouse         |
   | (image-based)     |   | (landmark-based)     |   | (landmark-based)         |
   |                   |   |                      |   |                          |
   | Center-crop ROI   |   | MediaPipe            |   | MediaPipe                |
   |   |               |   | HandLandmarker       |   | HandLandmarker           |
   |   v               |   |   |                  |   |   |                      |
   | Grayscale         |   |   v                  |   |   v                      |
   |   |               |   | 21 3D landmarks      |   | 21 3D landmarks          |
   |   v               |   |   |                  |   |   |                      |
   | Otsu threshold    |   |   v                  |   |   v                      |
   |   |               |   | Normalize            |   | Wrist -> cursor position |
   |   v               |   | (origin=wrist,       |   |   (interp + sensitivity  |
   | 64x64 tensor      |   |  scale=dist to lm 9) |   |    boost + smoothing)     |
   |   |               |   |   |                  |   |   |                      |
   |   v               |   |   v                  |   |   v                      |
   | SimpleCNNv2       |   | Flatten (63 values)  |   | Thumb-Index distance      |
   |   |               |   |   |                  |   |   |                      |
   |   v               |   |   v                  |   |   v                      |
   | Softmax           |   | scikit-learn SVM     |   | < threshold -> mouseDown  |
   |   |               |   |   |                  |   | > threshold -> mouseUp    |
   |   v               |   |   v                  |   |   v                      |
   | predicted_class + |   | predicted_class +    |   |   v                      |
   | confidence        |   | confidence           |   | pyautogui.moveTo /        |
   +--------+----------+   +----------+-----------+   |  mouseDown / mouseUp      |
            |                         |                | (direct OS control,      |
            +------------+------------+                |  bypasses signal path)   |
                         |                              +-------------------------+
                         v
        if confidence > 80% AND
        predicted_class in {"L-Shape", "Thumb"} AND
        gesture changed AND
        time since last trigger > 1.0s:
                         |
                         v
          Qt signal: trigger_play_pause.emit()
                         |
                         v
              +----------------------------+
              |  VideoPlayer (PyQt5 + VLC)  |
              |  media_player.py            |
              |  play_pause_video()         |
              +----------------------------+
```

**Why a background `QThread` instead of running the camera loop on the main thread?** The main thread must stay free to run Qt's event loop (drawing the window, handling button clicks). A `while True` camera-read-and-infer loop would block that event loop and freeze the GUI. So `GestureWorker` owns the camera and model inference entirely on its own thread, and the **only** way it's allowed to touch the GUI is through a Qt signal (`trigger_play_pause`) — Qt signals/slots are the thread-safe mechanism for background threads to talk to the GUI thread; calling GUI methods directly from another thread is unsafe in Qt.

---

## 4. The three modes — what they do, and why they're built the way they are

### Mode 0 — CNN Hand Gesture Classification (`SimpleCNNv2`)

**What happens:**
1. A fixed 300x300 box (ROI) is cropped from the center of the mirrored frame — the user places their hand there.
2. The ROI is converted to grayscale, then **Otsu's binary thresholding** turns it into a black/white silhouette.
3. The binary image becomes a tensor, resized to 64x64, normalized to [0, 1].
4. `SimpleCNNv2` outputs 10 class logits → softmax → predicted class + confidence.

**Why Otsu thresholding:** the Kaggle training dataset (LeapGestRecog) consists of infra-red, high-contrast greyscale hand images where the hand is a clean silhouette against a dark background. A live RGB webcam feed looks nothing like that out of the box — skin tone, background clutter, and lighting vary. Otsu's thresholding automatically finds the best cutoff to binarize *any* input frame into a similar hand-silhouette-on-black-background form, closing the gap between training data and live camera data. This preprocessing step alone raised test accuracy from 79.20% to 90.62%.

**Why gestures are trained from scratch (not transfer learning):** the input representation (binary silhouette, 64x64, 1 channel) is intentionally minimal and cheap to run in real time on the inference loop — a small 3-conv-block CNN is fast enough to classify every frame without lag, which matters more here than raw accuracy ceiling.

**Why only "L-Shape" and "Thumb" are wired to actions:** the model can recognize 10 gesture classes (Palm, L-Shape, Fist, Fist Moved, Thumb, Index Finger, OK Sign, Palm Moved, C-Shape, Down) because that's what the dataset provides, but only two are mapped to the single available action (Play/Pause) for this iteration of the project. The rest are classified but currently unused — the architecture supports adding more actions later without retraining.

### Mode 1 — MediaPipe Hand Gesture (SVM)

**What happens:**
1. Every frame is run through Google's pre-trained **MediaPipe HandLandmarker**, which returns 21 (x, y, z) landmark points per detected hand — this part is not trained by us, it's an off-the-shelf model.
2. The landmarks are normalized (`preprocess_landmarks`): translated so the wrist is the origin, then scaled by the distance from the wrist to the middle-finger-base landmark, and flattened into a 63-value feature vector.
3. That 63-d vector is fed into a **from-scratch-trained SVM** (`svm_gesture_model.pkl`), which classifies the hand pose and (if supported) returns a confidence score.

**Why normalize by wrist-origin and scale-by-landmark-9:** raw landmark coordinates depend on how close the hand is to the camera and where it is in the frame. Subtracting the wrist position removes dependence on hand *position*; dividing by the wrist-to-middle-finger-base distance removes dependence on hand *size/distance from camera*. This makes the same gesture produce nearly the same feature vector regardless of where or how close the hand is — which is exactly what a classifier trained on a modest, manually-collected dataset needs to generalize.

**Why SVM instead of another CNN here:** the input is already a compact, structured 63-number feature vector (not an image), so a classical ML classifier is a natural, lightweight, fast-to-train choice — no need for convolutional feature extraction when MediaPipe has already done the heavy lifting of turning pixels into landmark coordinates.

**Why this mode exists alongside the CNN mode:** it's a fundamentally different information source (hand *skeleton geometry* vs. hand *silhouette pixels*), useful as a comparison/fallback approach and to demonstrate two different ML techniques (deep learning vs. classical ML) solving the same problem.

### Mode 2 — MediaPipe Air Mouse

**What happens:**
1. Same MediaPipe HandLandmarker as Mode 1, tuned with higher confidence thresholds (`0.7`) since this mode drives direct pointer control and false detections are more disruptive here than a missed gesture classification.
2. The **wrist landmark** position is mapped from a padded region of the camera frame to full screen coordinates (`np.interp`), then movement is **amplified outward from the screen center** by a `SENSITIVITY_BOOST` factor (1.25x) — this compensates for the fact that a hand can only move within a limited physical range in front of the camera, but needs to reach every corner of a (usually much larger) screen.
3. An exponential smoothing filter (`smoothing_factor`) is applied to the cursor position before moving it, to prevent jittery, shaky landmark detections from translating into a jittery cursor.
4. **Clicking** is done by measuring the distance between the thumb tip and index fingertip landmarks — pinching them together (distance below a threshold) triggers `pyautogui.mouseDown()`; separating them triggers `mouseUp()`.

**Why pinch-to-click instead of a separate gesture classifier:** distance-between-two-landmarks is a simple geometric computation directly on MediaPipe's output — no extra model, no training data, no inference cost. It's deliberately the simplest possible interaction that still feels natural (pinch = "grab"/"click").

**Why this mode bypasses the Play/Pause signal path entirely:** it isn't trying to trigger a discrete app action — it's continuously driving the OS cursor position every frame via `pyautogui`, which is a fundamentally different, continuous kind of control compared to the discrete "detect gesture → fire one event" logic used by Modes 0 and 1.

---

## 5. Shared logic: debouncing gesture triggers

Modes 0 and 1 both feed into the same trigger logic in `GestureWorker.run()`:

```
if confidence_score > 80% and (now - last_gesture_time > 1.0s):
    if predicted_class in ["L-Shape", "Thumb"] and predicted_class != previous_gesture:
        trigger_play_pause.emit()
```

**Why all three conditions are needed:**
- **Confidence > 80%** — filters out uncertain/borderline classifications (e.g. hand mid-transition between two poses) that would otherwise cause false triggers.
- **Time since last trigger > 1s** — a person naturally holds a gesture for longer than one video frame; without a cooldown, a single held gesture would fire Play/Pause dozens of times per second.
- **Gesture changed since last frame** — prevents a *continuously held* gesture from re-triggering every time the cooldown expires; the user must show a different gesture (or drop and re-show the same one) to fire again.

Together these three checks implement a simple **debounce**, the same concept used for noisy physical buttons — translated here to a noisy, frame-by-frame ML classifier feeding a UI action that should only fire once per deliberate gesture.

---

## 6. Runtime application

### `ai_media_player.py` — entry point (runs in `.venv`)
- Loads configuration from environment variables via `python-dotenv` (`.env` file): `MODEL_PATH`, `HAND_LANDMARKER_MODEL_PATH`, `SVM_MODEL_PATH`, `VLC_PATH`. This keeps machine-specific absolute paths out of source control — anyone running the project just fills in their own `.env` from `.env.example`.
- Adds the VLC install directory to the DLL search path / PATH so `python-vlc` can locate `libvlc`.
- Starts the PyQt5 app (`media_player.start_video_player()`), which returns `(app, player)`.
- Spawns `GestureWorker` (a `QThread`), which:
  - Opens the webcam (`cv2.VideoCapture(0)`), forcing MJPEG format at 640x480. **Why MJPEG:** it's a compressed format that reduces per-frame data size and avoids buffer/timeout issues seen with raw/uncompressed capture on some camera drivers — the project's earlier WSL/usbipd development setup (documented in `cheetcode.txt`) made this especially necessary, and the setting was kept since it also helps latency on native Windows.
  - Loads the CNN model and both MediaPipe-based helpers (`HandGesture` for SVM mode, `AirMouse` for mouse mode) once, up front — model loading is comparatively slow, so it happens a single time before the frame loop starts, not per-frame.
  - Loops: reads a frame, checks which mode is currently selected in the UI dropdown (`player.get_gesture_model_id()`), routes to the matching pipeline (§4), and applies the debounce/trigger logic (§5).
  - On shutdown, releases the camera and closes both MediaPipe detectors, and explicitly releases the mouse button if AirMouse left it held down mid-pinch — otherwise the OS mouse button could remain "stuck" down after the app closes.

### `media_player.py` — GUI + video playback
- `VideoPlayer(QMainWindow)` embeds a `python-vlc` player instance inside a Qt widget, using the platform-appropriate handle (`set_hwnd` on Windows, `set_xwindow` on Linux, `set_nsobject` on macOS) — VLC renders video directly into that widget rather than PyQt5 decoding video itself.
- UI controls: Open Files, Previous, Play/Pause, Next, and a dropdown to choose the active gesture-recognition mode. **This dropdown's selected value is exactly the `gesture_model_id`** read every frame by `GestureWorker` — the UI and the background thread share state through this one method (`get_gesture_model_id()`), not through any more complex message-passing.
- `play_pause_video()` is connected to the worker's `trigger_play_pause` Qt signal — this is the one and only point where the background gesture-detection thread is allowed to affect playback state, keeping the thread boundary narrow and safe.

---

## 7. Data & training pipeline (run in `.modeltrain`, not at inference time)

```
Kaggle hand-gesture dataset (LeapGestRecog: infra-red/greyscale hand images,
10 subjects x 10 gestures)
        |
        v
LeapGestureDataset (lib/LeapGestureDataset.py)
  - splits by SUBJECT, not by image (train subjects 00-07, test subjects 08-09)
  - loads each image grayscale, applies Otsu inverse-threshold binarization
        |
        v
model_train.py
  - GPU-side augmentation (ElasticTransform, ColorJitter, RandomHorizontalFlip,
    RandomAffine w/ shear) simulating glare, blur, and hand-angle variation
  - resize to 64x64, normalize to [0,1]
  - trains SimpleCNNv2 for 20 epochs, CrossEntropyLoss + Adam(lr=1e-3)
  - evaluates on held-out subjects, saves cnn_gesture_model_new.pth
```

**Why split by subject instead of randomly shuffling all images:** if images of the same person's hand appear in both train and test sets, the model can partly "memorize" that person's specific hand shape/skin tone rather than learning the gesture itself — inflating accuracy in a way that wouldn't hold up for a brand-new user. Testing only on subjects 08-09 (never seen during training) gives a realistic estimate of how well the model generalizes to a new person sitting down in front of the webcam.

**Why augmentation is applied only during training:** the goal is to simulate the variability a live webcam will show (different lighting, hand angle, slight blur) that the clean, controlled dataset images don't naturally contain — without augmentation, the model overfits to the dataset's narrow conditions. Augmentation is skipped at evaluation/inference time because you want to measure/predict on realistic, undistorted input, not artificially perturbed input.

For the SVM landmark pipeline, `mediapipe_datacapture.py` (run in `.modeltrain`, since it needs `cv2.imshow` + mouse callbacks) is the data-collection tool: it runs MediaPipe HandLandmarker live, lets the user click **START/PAUSE** in an OpenCV window, and appends normalized 63-feature rows + a `GESTURE_ID` label to `hand_gestures_dataset.csv`, which is later used to train `svm_gesture_model.pkl`.

`capture_images.py` (also `.modeltrain`) is the equivalent raw-image capture tool used to build/extend the CNN's image dataset.

---

## 8. Supporting / standalone scripts (development & experimentation, run in `.modeltrain`)

| File | Purpose |
|---|---|
| `webcam.py` | Standalone CNN-only live demo (no PyQt5, no VLC) with an OpenCV threshold trackbar for tuning Otsu binarization live, and a second window showing "what the AI sees" (the binary ROI) — used to visually debug the CNN pipeline in isolation. |
| `mediapipe_track.py` | Standalone Air Mouse demo — same logic as `lib/mediapipe/AirMouse.py`, predates the `AirMouse` class refactor used by the production app. |
| `mediapipe_test.py` | Standalone SVM-landmark live classifier demo — same logic as `lib/mediapipe/hand_gesture.py`, predates the `HandGesture` class refactor. |
| `mediapipe_datacapture.py` | Data-collection tool for the SVM pipeline (see §7). |
| `capture_images.py` | Data-collection tool for the CNN pipeline (see §7). |
| `model_train.py` | Offline training script for `SimpleCNNv2` (see §7). |

These scripts all need `cv2.imshow`-based GUI windows for live preview/labeling, which is precisely why they live in `.modeltrain` (full `opencv-python`) and are never imported by the production app.

---

## 9. Tech stack

- **UI / app shell:** PyQt5
- **Video playback:** python-vlc (bundled VLC engine)
- **Camera capture:** OpenCV — `opencv-python-headless` in production, full `opencv-python` in `.modeltrain`
- **Deep learning:** PyTorch + torchvision (custom CNN, GPU-accelerated preprocessing via `torchvision.transforms.v2`)
- **Hand landmark detection:** Google MediaPipe Tasks API (`HandLandmarker`, pre-trained `.task` model file)
- **Classical ML:** scikit-learn SVM (trained from scratch on collected landmark data, serialized via `joblib`)
- **OS automation:** `pyautogui` (mouse control for Air Mouse mode)
- **Config:** `python-dotenv` + a project-root `.env` file (see `.env.example`)

## 10. Setup / running it

**Production app:**
1. Create/activate `.venv`, then `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and fill in real paths: `MODEL_PATH`, `HAND_LANDMARKER_MODEL_PATH`, `SVM_MODEL_PATH`, `VLC_PATH`.
3. Run `python hand_gesture_cnn/ai_media_player.py`.
4. In the app: click **Open Files** to load a playlist, pick a gesture mode from the dropdown, and hold up **L-Shape** or **Thumb** to toggle Play/Pause, or switch to **MediaPipe Air Mouse** to control the OS cursor with your hand.

**Model training / data collection:**
1. Create/activate `.modeltrain`, then `pip install -r requirements-model-train.txt`.
2. Run `capture_images.py` or `mediapipe_datacapture.py` to collect new data, or `model_train.py` to retrain the CNN — these scripts open their own `cv2` windows and are meant to be run standalone, never alongside the PyQt5 app.

---

## 11. Project history / naming notes

- `README.md` documents an earlier **proposal** that planned to use a fine-tuned **MobileNetV3-Large** running inside a WSL/WSLg + `usbipd-win` USB-passthrough setup, triggering global OS media keys.
- The **as-built** project instead runs natively on Windows, uses a small custom CNN trained from scratch, controls the app's own embedded VLC player via a Qt signal (not global media keys), and adds two modes beyond the original proposal — the MediaPipe SVM classifier and the MediaPipe Air Mouse.
- `cheetcode.txt` retains the old WSL USB-passthrough (`usbipd`) command reference from that earlier development setup.
- `models/` contains multiple saved checkpoints across iterations: `cnn_gesture_model.pth`, `cnn_gesture_model_new.pth` (current, used by the app), `simple_cnn_v2_gesture_model.pth`, plus `hand_landmarker.task` (MediaPipe's pretrained model) and `svm_gesture_model.pkl`.
