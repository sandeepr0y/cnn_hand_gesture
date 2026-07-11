# AI Media Player — Human-Computer Interaction by Hand Gesture

## 1. What this project is

**AI Media Player** is a capstone project that replaces the mouse/keyboard/remote with **hand gestures captured from a webcam** to control a desktop video player — and, beyond the player itself, the whole desktop. A live camera feed is analyzed frame-by-frame by one of two interchangeable, user-selectable recognition **backends**, chosen from a dropdown in the running app:

1. **CNN Hand Gesture Classification** — a CNN trained from scratch on a Kaggle hand-gesture dataset, classifying the raw image of the hand. Currently used gestures: **"L-Shape"** and **"Thumb"**, both mapped to **Play/Pause**. This backend is intentionally frozen and untouched by the MediaPipe merge described below.
2. **MediaPipe (AI-HCI Engine)** — Google's pre-trained MediaPipe HandLandmarker extracts hand skeleton landmarks; an SVM (trained from scratch on landmark data collected for this project) classifies the hand pose, and a full interaction engine turns that classification into OS-level actions across four gesture-switchable sub-modes: **Mouse**, **Drawing**, **Air-Keyboard**, and **Voice**. Unlike the CNN backend, this one does not drive the video player's Play/Pause at all — it drives the operating system (cursor, clicks, drawing canvas, typed text, spoken conversation with a local LLM) directly.

**Entry point (production):** `main.py`, at the repo root, run inside the `.venv` virtual environment. There is exactly one way to launch the app — `python main.py` — regardless of which backend you pick from the in-app dropdown.

**Why two backends instead of one:** they demonstrate two different ML approaches solving a related problem — a deep CNN classifying raw hand-silhouette pixels vs. a classical SVM classifying MediaPipe's landmark geometry, feeding a much richer FSM-driven interaction layer. The dropdown lets both be shown side by side in the same running app without either one affecting the other's code.

---

## 2. Code layout

The whole application lives under one `app/` package, imported from a single root `main.py` — there is no `sys.path` bridging trick anywhere; every internal import is a normal, fully-qualified Python import.

```
cnnhandgesture/
  main.py                     <- the one entry point: env/.env loading, VLC dll-path setup,
                                  builds the VideoPlayer + GestureWorker, wires Qt signals, runs
                                  the event loop
  app/
    ui/
      video_player.py          <- VideoPlayer (PyQt5 + VLC), the dropdown, the MediaPipe preview panel
    gesture_worker.py           <- GestureWorker (QThread): owns the webcam, routes each frame to
                                    whichever backend is selected
    cnn/                        <- CNN backend: SimpleCNN/SimpleCNNv2, LeapGestureDataset,
                                    training/ (capture_images.py, model_train.py, webcam.py)
    mediapipe/                  <- MediaPipe/AI-HCI backend: runtime.py, core/, modules/, config/,
                                    utils/, models/, dataset_tools/, tests/, GESTURE_GUIDE.txt
  models/                       <- CNN backend's checkpoints (cnn_gesture_model*.pth, etc.)
  legacy/                       <- retired/superseded standalone scripts, kept for reference (not
                                    deleted, not imported by anything): mediapipe_test.py,
                                    mediapipe_track.py, mediapipe_datacapture.py, the old
                                    HandGesture/AirMouse classes (mediapipe/), and the old bare-SVM
                                    demo's dataset (hand_gestures_dataset.csv)
```

**Why this shape:** the app used to be two physically separate projects (a PyQt5 video player and a standalone MediaPipe engine), bridged at runtime by inserting one project's directory onto the other's `sys.path`. That worked, but it meant two different import conventions, two different "what's the project root" answers, and no single obvious place to start reading the code. Consolidating under one `app/` package with one root `main.py` removes all of that — `app.mediapipe.runtime`, `app.cnn.nn`, `app.ui.video_player` are just regular importable subpackages now, resolvable from any script anywhere in the tree as long as the repo root is on `sys.path` (which every entry point below arranges for itself).

---

## 3. One virtual environment

The whole project — the production app (`main.py`), CNN training/data-collection (`app/cnn/training/`), and the MediaPipe dataset tools (`app/mediapipe/dataset_tools/`) — runs from a single root `.venv`. `pip install -r requirements.txt` is the only environment setup this project needs.

**Why this wasn't always true:** the production app's GUI is built with **PyQt5**, which owns the Qt event loop and the application's window. OpenCV's *full* package (`opencv-python`) bundles its own GUI backend (`highgui`) so that `cv2.imshow()`, trackbars, and mouse callbacks work — and on some OpenCV builds, that backend is itself Qt-based, which risks **two Qt runtimes loaded in the same process** (window/event-loop clashes, crashes, DLL conflicts). For a long time this project avoided the risk entirely by never installing a GUI-enabled OpenCV alongside PyQt5: the production env used `opencv-python-headless` (no GUI code at all), and anything needing `cv2.imshow` — CNN training/data-collection, MediaPipe's `dataset_tools/` — ran in its own separate venv with the full package instead. That's why, historically, this repo had a `.modeltrain` venv and a second venv under `app/mediapipe/`.

**Why one venv is fine now:** checked empirically (`cv2.getBuildInformation()`) — the `opencv-python` build currently in use has a **WIN32UI** GUI backend, not a Qt-based one. There's no second Qt runtime to conflict with, so `cv2.imshow` (needed by `app/cnn/training/*.py` and `app/mediapipe/dataset_tools/*.py`) and PyQt5 (needed by `main.py`) coexist in the same process without issue — verified by launching `main.py` with the full `opencv-python` package installed and confirming the window opens with no crash, alongside the full test suite. If a future `opencv-python` release switches back to a Qt-based GUI backend, re-check this before trusting the two together again.

**Why the MediaPipe/AI-HCI backend's live preview is still an embedded `QLabel` panel, not a `cv2.imshow` window** (see §5, Mode 1): independent of the Qt-conflict question, a bare `cv2.imshow` window is a second, unmanaged OS window outside Qt's layout — worse UX than a panel embedded in the player window itself. That design choice stands regardless of which OpenCV build is installed.

`requirements-model-train.txt` and `app/mediapipe/requirements.txt` document the narrower per-purpose dependency sets from that earlier multi-venv era; they're superseded by the root `requirements.txt` and no longer needed, but are left in place for reference. `.gitignore` excludes `.venv` — a disposable, machine-specific environment, not version-controlled.

---

## 4. High-level architecture (full flow)

```
                        +------------------------------+
                        |   Webcam (OpenCV, MJPEG)      |
                        +---------------+----------------+
                                        | raw BGR frame
                                        v
                     +-------------------------------------+
                     |   GestureWorker (QThread)             |
                     |   app/gesture_worker.py               |
                     +---------------+-----------------------+
                                      | gesture_model_id (0/1)
                                      | chosen from UI dropdown
                        +-------------+--------------+
                        |                            |
                        v                            v
             +-------------------+       +---------------------------+
             | Mode 0: CNN       |       | Mode 1: MediaPipe          |
             | (image-based,     |       | (AI-HCI Engine, landmark-  |
             |  UNTOUCHED)        |       |  based, delegates every    |
             |                   |       |  frame to                  |
             | Center-crop ROI   |       |  app.mediapipe.runtime)    |
             |   |               |       |                            |
             |   v               |       | app.mediapipe.core.detector|
             | Grayscale         |       | (HandDetector, MediaPipe)  |
             |   |               |       |   |                        |
             |   v               |       |   v                        |
             | Otsu threshold    |       | FeatureEngineer -> 63-d    |
             |   |               |       |   |                        |
             |   v               |       |   v                        |
             | 64x64 tensor      |       | GestureClassifier (SVM)    |
             |   |               |       |   |                        |
             |   v               |       |   v                        |
             | SimpleCNNv2       |       | GestureMapper (debounce/   |
             | (app.cnn.nn)      |       | stability/cooldown)        |
             |   |               |       |   |                        |
             |   v               |       |   v                        |
             | Softmax           |       | ModeManager FSM (Idle /    |
             |   |               |       | Mouse / Drawing / Keyboard |
             |   v               |       | / Voice)                   |
             | predicted_class + |       |   |                        |
             | confidence        |       |   v                        |
             +--------+----------+       | Mouse/Drawing/Keyboard/    |
                      |                  | Voice modules -> OS cursor,|
                      |                  | canvas, typed text (LLM-   |
                      |                  | corrected), spoken LLM     |
                      |                  | reply -- ALL direct OS/    |
                      |                  | canvas/LLM side effects,   |
                      |                  | bypasses Play/Pause entirely|
                      |                  |   |                        |
                      |                  |   v                        |
                      |                  | HUD overlay drawn onto     |
                      |                  | frame, emitted via         |
                      |                  | frame_ready(QImage) signal |
                      |                  +---------------------------+
                      v                                |
        if confidence > 80% AND                        v
        predicted_class in {"L-Shape", "Thumb"} AND     QLabel preview panel
        gesture changed AND                             in the player window
        time since last trigger > 1.0s:                 (visible only while
                      |                                  MediaPipe mode is
                      v                                  selected)
          Qt signal: trigger_play_pause.emit()
                      |
                      v
              +----------------------------+
              |  VideoPlayer (PyQt5 + VLC)  |
              |  app/ui/video_player.py     |
              |  play_pause_video()         |
              +----------------------------+
```

**Why a background `QThread` instead of running the camera loop on the main thread?** The main thread must stay free to run Qt's event loop (drawing the window, handling button clicks). A `while True` camera-read-and-infer loop would block that event loop and freeze the GUI. So `GestureWorker` owns the camera and model inference entirely on its own thread, and the **only** ways it's allowed to touch the GUI are through Qt signals — `trigger_play_pause` (CNN mode) and `frame_ready` (MediaPipe mode) — Qt signals/slots are the thread-safe mechanism for background threads to talk to the GUI thread; calling GUI methods directly from another thread is unsafe in Qt.

**Why this same thread is safe to run AI_HCI's LLM calls on:** the Air-Keyboard's handwriting-recognition and spelling-correction calls (`finish_word()`, `submit_to_llm()`) hit a local Ollama server synchronously. Because they execute inside `GestureWorker.run()` — never on the Qt main thread — a slow LLM reply stalls the camera/gesture loop for a moment but never freezes the window or its controls, which is the actual requirement.

---

## 5. The two backends — what they do, and why they're built the way they are

### Mode 0 — CNN Hand Gesture Classification (`SimpleCNNv2`) — unchanged

**What happens:**
1. A fixed 300x300 box (ROI) is cropped from the center of the mirrored frame — the user places their hand there.
2. The ROI is converted to grayscale, then **Otsu's binary thresholding** turns it into a black/white silhouette.
3. The binary image becomes a tensor, resized to 64x64, normalized to [0, 1].
4. `SimpleCNNv2` (`app/cnn/nn/SimpleCNNv2.py`) outputs 10 class logits → softmax → predicted class + confidence.

**Why Otsu thresholding:** the Kaggle training dataset (LeapGestRecog) consists of infra-red, high-contrast greyscale hand images where the hand is a clean silhouette against a dark background. A live RGB webcam feed looks nothing like that out of the box — skin tone, background clutter, and lighting vary. Otsu's thresholding automatically finds the best cutoff to binarize *any* input frame into a similar hand-silhouette-on-black-background form, closing the gap between training data and live camera data. This preprocessing step alone raised test accuracy from 79.20% to 90.62%.

**Why gestures are trained from scratch (not transfer learning):** the input representation (binary silhouette, 64x64, 1 channel) is intentionally minimal and cheap to run in real time on the inference loop — a small 3-conv-block CNN is fast enough to classify every frame without lag, which matters more here than raw accuracy ceiling.

**Why only "L-Shape" and "Thumb" are wired to actions:** the model can recognize 10 gesture classes (Palm, L-Shape, Fist, Fist Moved, Thumb, Index Finger, OK Sign, Palm Moved, C-Shape, Down) because that's what the dataset provides, but only two are mapped to the single available action (Play/Pause) for this iteration of the project. The rest are classified but currently unused.

**This backend was deliberately left untouched by the MediaPipe merge and the subsequent restructure** — none of its logic, model files, or trigger behavior changed; only its files' location moved (`hand_gesture_cnn/lib/` → `app/cnn/`).

### Mode 1 — MediaPipe (AI-HCI Engine)

**What happens:** every frame is handed to `app/mediapipe/runtime.py`'s `process_frame()` — the exact same engine that can also be driven by its own standalone `cv2.imshow`-based loop (still works: `python app/mediapipe/main.py`, or `python -m app.mediapipe.main`) or by an external host's frame loop, which is what `GestureWorker` is:

1. **`HandDetector`** (`app/mediapipe/core/detector.py`) — MediaPipe HandLandmarker (Tasks API), returns 21 (x, y, z) landmarks.
2. **`FeatureEngineer`** — normalizes to a wrist-origin, wrist-to-middle-knuckle-scaled 63-d feature vector.
3. **`GestureClassifier`** — an SVM (or Random Forest / "best", per `app/mediapipe/config/constants.py`'s `ACTIVE_MODEL`) predicts one of 19 gesture ids (0–18: 10 base poses, 5 mode-activation, 4 new mouse-only click/drag poses) plus a confidence score and top-k predictions.
4. **`GestureMapper`** — applies its own independent stability-frame + cooldown debounce (see §6) and turns a raw gesture id + current sub-mode into a command string.
5. **`ModeManager`** — a strict single-active-sub-mode FSM: Idle / Mouse / Drawing / Keyboard / Voice. Ids 10–14 are frozen, global mode-switch gestures; ids 0–9 are reinterpreted per sub-mode (the full table lives in `app/mediapipe/GESTURE_GUIDE.txt` — not duplicated here, since it's generated to track `app/mediapipe/config/constants.py` directly).
6. **Mouse / Drawing / Air-Keyboard / Voice modules** — execute the mapped command: move/click/scroll/drag the OS cursor, draw/erase/save a canvas overlay, air-write letters that get read by a local vision LLM (`moondream` via Ollama) and spelling-corrected by a local text LLM (`gemma2:2b`) before being typed into whatever window has OS focus, or run a full listen→transcribe (faster-whisper)→LLM reply→speak (pyttsx3) voice conversation.
7. **HUD** — mode name, FPS, and top-3 gesture confidences are drawn onto the frame.

The returned frame (landmarks + HUD + any drawing/keyboard canvas already baked in) is converted to a `QImage` and emitted via `GestureWorker.frame_ready`, which `app/ui/video_player.py` paints into an embedded, MediaPipe-mode-only `QLabel` preview panel.

**Why this one backend replaced the old bare "MediaPipe Hand Gesture (SVM)" and "MediaPipe Air Mouse" dropdown entries:** those two were strict subsets of what the full AI-HCI engine's Mouse sub-mode already does (continuous wrist-tracked cursor plus click/scroll/drag gestures) and its SVM classification (now feeding four sub-modes instead of one bare classifier). Retiring the old ones and pointing the dropdown at the richer engine is a strict upgrade with no lost capability. Their code — the old `HandGesture`/`AirMouse` classes and the standalone demo scripts that predate them — now lives in `legacy/` (see §9), not imported by anything in `app/`.

**Why this backend never triggers Play/Pause:** it isn't trying to control the embedded VLC player at all — it's a general OS-interaction engine (cursor, canvas, typed text, voice) with its own four-sub-mode vocabulary. `GestureWorker` keeps `predicted_class = None` while in MediaPipe mode, so the CNN-only Play/Pause debounce block (§6) naturally never fires for it.

**Safety on mode switch / shutdown:** `MouseController.release()` and `VoiceAssistant.reset_session()` are already wired to the engine's own `MODE_EXITED` event (in `app/mediapipe/runtime.py`'s `build_app()`), so a single `mode_manager.force_idle()` call — made whenever the dropdown flips away from MediaPipe mid-session, and again on app shutdown — is enough to release a stuck drag, stop an in-progress stroke, and close any open microphone stream.

---

## 6. Shared logic: debouncing gesture triggers

**CNN mode (Mode 0)** — `GestureWorker.run()` implements its own simple debounce for the Play/Pause trigger:

```
if confidence_score > 80% and (now - last_gesture_time > 1.0s):
    if predicted_class in ["L-Shape", "Thumb"] and predicted_class != previous_gesture:
        trigger_play_pause.emit()
```

- **Confidence > 80%** — filters out uncertain/borderline classifications.
- **Time since last trigger > 1s** — a person naturally holds a gesture for longer than one video frame; without a cooldown, a single held gesture would fire Play/Pause dozens of times per second.
- **Gesture changed since last frame** — prevents a *continuously held* gesture from re-triggering every time the cooldown expires.

**MediaPipe mode (Mode 1)** — has its own, separate debounce system inside `app/mediapipe/core/gesture_mapper.py`, unrelated to the block above (which never fires for this mode since `predicted_class` stays `None`): discrete commands require `GESTURE_CONFIRMATION_FRAMES` (3) consecutive confirmed frames plus a `GESTURE_COOLDOWN` (0.3s) before re-firing, while continuous actions (drawing, dragging, air-writing) have zero debounce by design — see `app/mediapipe/GESTURE_GUIDE.txt` §3 for the full continuous-vs-discrete gesture list.

Both are the same debounce *concept* — the noisy-physical-button pattern applied to a noisy, frame-by-frame ML classifier — implemented independently because they serve different action types (one Qt signal vs. an entire FSM of OS-level commands).

---

## 7. Runtime application

### `main.py` (repo root) — the one entry point
- Loads configuration from environment variables via `python-dotenv` (`.env` file): only `MODEL_PATH` is required (the CNN's checkpoint path). `VLC_PATH` is optional (defaults to the standard Windows install path). The MediaPipe backend resolves its own model paths from `app/mediapipe/config/paths.py`, relative to `app/mediapipe/`'s own project root — no env vars needed for it.
- Adds the VLC install directory to the DLL search path / PATH so `python-vlc` can locate `libvlc` — this must happen *before* `app.ui.video_player` is imported, since that module imports `vlc` at load time.
- Builds the PyQt5 app + `VideoPlayer` (`app.ui.video_player.start_video_player()`), builds `GestureWorker(player, MODEL_PATH)`, wires `trigger_play_pause`/`frame_ready`, starts the worker thread, runs the Qt event loop.

### `app/gesture_worker.py` — the camera/inference thread
- `GestureWorker(QThread)`:
  - Opens the webcam (`cv2.VideoCapture(0)`), forcing MJPEG format at 640x480 — one capture shared by both backends.
  - Loads the CNN model once, up front.
  - **Lazily** builds the AI-HCI engine (`HandDetector`, `FeatureEngineer`, `GestureClassifier`, and `app.mediapipe.runtime.build_app()`) the first time the dropdown is set to MediaPipe mode, wrapped in a try/except (`_ensure_ai_hci()`) — a missing Ollama server or model file logs an error instead of crashing the whole app, so CNN mode keeps working regardless of the MediaPipe backend's health.
  - Loops: reads a frame, checks which mode is currently selected in the UI dropdown, and routes to CNN's inline pipeline or to `app.mediapipe.runtime.process_frame()`; emits `frame_ready(QImage)` in MediaPipe mode.
  - Detects dropdown transitions *away from* MediaPipe mode mid-session and calls `mode_manager.force_idle()` on the cached engine so nothing is left stuck active.
  - On shutdown, releases the camera and, if the AI-HCI engine was ever built, calls `force_idle()` and closes its `HandDetector`.

### `app/mediapipe/main.py` — still runnable standalone
- `python app/mediapipe/main.py` (or `python -m app.mediapipe.main`) builds `Camera`/`HandDetector`/`FeatureEngineer`/`GestureClassifier`, calls `runtime.build_app()`, then loops calling `runtime.process_frame()` followed by its own `cv2.imshow`/`waitKey`/quit-key handling — the identical engine `GestureWorker` embeds, just with its original standalone display loop instead of a Qt preview panel.

### `app/mediapipe/runtime.py` — the reusable engine
- `build_app(frame_width, frame_height)` — wires every AI-HCI subsystem together.
- `process_frame(app, detector, feature_engineer, classifier, frame, last_hand_seen, confidence_topk, hand_lost_timeout) -> (frame, last_hand_seen)` — the full per-frame detect → classify → map → dispatch → draw pipeline, with zero display or camera-ownership coupling, so both `app/mediapipe/main.py`'s own loop and `GestureWorker`'s loop call the identical code path.

### `app/ui/video_player.py` — GUI + video playback
- `VideoPlayer(QMainWindow)` embeds a `python-vlc` player instance inside a Qt widget.
- UI controls: Open Files, Previous, Play/Pause, Next, and a dropdown offering exactly **CNN** / **MediaPipe**.
- A `QLabel` preview panel (`self.ai_hci_preview`) is added to the layout, hidden by default and shown only while MediaPipe mode is selected (toggled from the dropdown's `currentIndexChanged`) — this is where the AI-HCI engine's HUD/landmarks/canvas frame is painted, via `update_ai_hci_preview(qimage)` connected to `GestureWorker.frame_ready`.
- `play_pause_video()` remains connected only to `trigger_play_pause` (CNN mode) — the MediaPipe backend never touches it.

---

## 8. Data & training pipeline (CNN) (offline, not run at inference time)

```
Kaggle hand-gesture dataset (LeapGestRecog: infra-red/greyscale hand images,
10 subjects x 10 gestures)
        |
        v
LeapGestureDataset (app/cnn/LeapGestureDataset.py)
  - splits by SUBJECT, not by image (train subjects 00-07, test subjects 08-09)
  - loads each image grayscale, applies Otsu inverse-threshold binarization
        |
        v
app/cnn/training/model_train.py
  - GPU-side augmentation (ElasticTransform, ColorJitter, RandomHorizontalFlip,
    RandomAffine w/ shear) simulating glare, blur, and hand-angle variation
  - resize to 64x64, normalize to [0,1]
  - trains SimpleCNNv2 for 20 epochs, CrossEntropyLoss + Adam(lr=1e-3)
  - evaluates on held-out subjects, saves cnn_gesture_model_new.pth
```

**Why split by subject instead of randomly shuffling all images:** if images of the same person's hand appear in both train and test sets, the model can partly "memorize" that person's specific hand shape/skin tone rather than learning the gesture itself — inflating accuracy in a way that wouldn't hold up for a brand-new user.

**Why augmentation is applied only during training:** the goal is to simulate the variability a live webcam will show without contaminating the accuracy measurement with artificially perturbed evaluation input.

For the SVM landmark pipeline, data collection/training lives entirely inside `app/mediapipe/dataset_tools/` (its own standalone environment) — see `app/mediapipe/GESTURE_GUIDE.txt` §5 for the exact retraining steps (`collect_data.py` / `collect_new_gestures.py` → `merge_datasets.py` → `train_andcompare.py` → `realtime_test.py`), all run from the repo root, e.g. `python app/mediapipe/dataset_tools/collect_data.py`.

`app/cnn/training/capture_images.py` is the equivalent raw-image capture tool used to build/extend the CNN's image dataset.

---

## 9. `legacy/` — retired standalone scripts (not deleted, not imported by anything)

| File | Status |
|---|---|
| `legacy/mediapipe_test.py` | Standalone SVM-landmark live classifier demo, predates the `HandGesture` class and the AI-HCI merge. Fully self-contained (duplicates the classification logic inline) — does **not** import `legacy/mediapipe/hand_gesture.py`. Already references a hardcoded model path from a prior dev machine; not runnable as-is without editing that path. |
| `legacy/mediapipe_track.py` | Standalone Air Mouse demo, same status as above (self-contained, doesn't import `legacy/mediapipe/AirMouse.py`, hardcoded stale path). |
| `legacy/mediapipe_datacapture.py` | Legacy data-collection tool for the pre-merge bare SVM pipeline — superseded by `app/mediapipe/dataset_tools/` for the model the production app now loads. Hardcoded stale path. |
| `legacy/hand_gestures_dataset.csv` | The old bare-SVM demo's dataset, collected by `mediapipe_datacapture.py` above. |
| `legacy/mediapipe/hand_gesture.py`, `legacy/mediapipe/AirMouse.py` | The original `HandGesture`/`AirMouse` classes from before the AI-HCI merge. Already unused by everything — including the demo scripts above, which duplicate the logic inline rather than importing these classes. Kept for reference only. |

`app/cnn/training/webcam.py`, `model_train.py`, and `capture_images.py` remain **current, active** CNN tooling — they are not in `legacy/`.

---

## 10. Tech stack

- **UI / app shell:** PyQt5
- **Video playback:** python-vlc (bundled VLC engine)
- **Camera capture:** OpenCV — `opencv-python-headless` in production, full `opencv-python` in the training/data-collection environments
- **Deep learning (CNN backend):** PyTorch + torchvision (custom CNN, GPU-accelerated preprocessing via `torchvision.transforms.v2`)
- **Hand landmark detection (MediaPipe backend):** Google MediaPipe Tasks API (`HandLandmarker`, pre-trained `.task` model file), via `app/mediapipe/core/detector.py`
- **Classical ML (MediaPipe backend):** scikit-learn SVM / Random Forest (trained from scratch on collected landmark data, serialized via `joblib`)
- **Local LLM orchestration (MediaPipe backend, Voice & Air-Keyboard sub-modes):** Ollama, running `gemma2:2b` (text: voice replies, tool-call routing, spelling correction) and `moondream` (vision: reading air-written handwriting) — both fully offline once pulled (`ollama pull gemma2:2b`, `ollama pull moondream`), via one shared `LLMClient`
- **Speech-to-text:** faster-whisper (`WHISPER_MODEL_SIZE="base"`, CPU, lazy-loaded, one-time HF hub download on first use)
- **Text-to-speech:** pyttsx3 (SAPI5 on Windows), with an OS-level fallback
- **Microphone capture:** sounddevice (streaming `InputStream`, non-blocking)
- **OS automation:** `pyautogui` (mouse control, Air-Keyboard typing), `pynput` (transitive AI-HCI dependency)
- **Config:** `python-dotenv` + a project-root `.env` file (CNN backend, see `.env.example`) and `app/mediapipe/config/` (MediaPipe backend, self-contained, no `.env` needed)

## 11. Setup / running it

**Everything — production app, CNN training, MediaPipe dataset tools — uses the one root `.venv`:**
1. Create/activate the root `.venv`, then `pip install -r requirements.txt` (the CNN backend's deps, the MediaPipe/AI-HCI engine's runtime deps, and the training/data-collection tools' deps, all in one file — see §3).
2. Copy `.env.example` to `.env` and fill in `MODEL_PATH` (and `VLC_PATH` if VLC isn't installed at the default location) — this is the only environment variable the app requires.
3. For MediaPipe mode: confirm `app/mediapipe/models/hand_landmarker.task` and `app/mediapipe/models/svm_gesture_model.pkl` exist, and that a local Ollama server is running with both models pulled: `ollama pull gemma2:2b`, `ollama pull moondream`. Voice and Air-Keyboard sub-modes won't work without this; the rest of the app (CNN mode, and MediaPipe's Mouse/Drawing sub-modes) works without Ollama at all.
4. Run `python main.py` from the repo root.
5. In the app: click **Open Files** to load a playlist, pick **CNN** to toggle Play/Pause with L-Shape/Thumb, or pick **MediaPipe** to enable the full AI-HCI engine (a preview panel appears; use the mode-activation gestures in `app/mediapipe/GESTURE_GUIDE.txt` to enter Mouse/Drawing/Keyboard/Voice sub-modes).

**Model training / data collection** (same `.venv`, no separate environment needed):
1. CNN: `python app/cnn/training/capture_images.py` or `python app/cnn/training/model_train.py` from the repo root.
2. MediaPipe/SVM: `python app/mediapipe/dataset_tools/register_gestures.py --fresh` to collect a full gesture vocabulary from scratch (see its module docstring), or the individual `app/mediapipe/dataset_tools/*.py` scripts for targeted re-collection — see `app/mediapipe/GESTURE_GUIDE.txt` §5. These write directly to `app/mediapipe/models/svm_gesture_model.pkl` / `random_forest_gesture_model.pkl`, the exact paths the production app's MediaPipe backend loads from — no manual copying needed.

---

## 12. Project history / naming notes

- `README.md` documents an earlier **proposal** that planned to use a fine-tuned **MobileNetV3-Large** running inside a WSL/WSLg + `usbipd-win` USB-passthrough setup, triggering global OS media keys.
- The **as-built** project instead runs natively on Windows, uses a small custom CNN trained from scratch, controls the app's own embedded VLC player via a Qt signal (not global media keys), and originally added two more modes beyond the original proposal — a bare MediaPipe SVM classifier and a bare MediaPipe Air Mouse.
- **The MediaPipe/AI-HCI merge (2026-07):** those two bare modes were retired and replaced by embedding a second, previously-standalone project (`AI_HCI/`) — a much richer MediaPipe+SVM engine with its own gesture-driven FSM (Mouse/Drawing/Air-Keyboard/Voice sub-modes), event bus, HUD, and local-LLM integration — as the single "MediaPipe" dropdown entry.
- **The unification restructure (2026-07):** the two previously-separate project trees (`hand_gesture_cnn/` and `AI_HCI/`), bridged at runtime by a `sys.path.insert()` hack, were merged into one `app/` package under a single root `main.py`. `AI_HCI/` became `app/mediapipe/` (every internal import mechanically rewritten from `from config...`/`from core...`/`from modules...`/`from utils...` to `from app.mediapipe...`); `hand_gesture_cnn/lib/` became `app/cnn/`; the video player GUI became `app/ui/video_player.py`; the `GestureWorker` class moved to its own `app/gesture_worker.py`; retired/superseded standalone scripts (the pre-merge bare `HandGesture`/`AirMouse` classes and their demo scripts) moved to `legacy/`, kept for reference but imported by nothing. The CNN backend's logic was untouched throughout both the merge and the restructure — only its files' location changed. See §2–§7 above for the resulting layout and integration details.
- `cheetcode.txt` retains the old WSL USB-passthrough (`usbipd`) command reference from the original proposal's development setup.
- `models/` (repo root, CNN backend) contains multiple saved checkpoints across iterations: `cnn_gesture_model.pth`, `cnn_gesture_model_new.pth` (current, used by the app), `simple_cnn_v2_gesture_model.pth`. It also still contains `hand_landmarker.task` and `svm_gesture_model.pkl` from before the AI-HCI merge — these are now unused duplicates of the copies under `app/mediapipe/models/` (the ones actually loaded), left in place rather than deleted.
- `app/mediapipe/GESTURE_GUIDE.txt` is the authoritative, up-to-date reference for the MediaPipe backend's full gesture vocabulary, mode-switching rules, continuous-vs-discrete debounce behavior, and one-time Ollama setup steps — intentionally not duplicated in this document so it can't drift out of sync with `app/mediapipe/config/constants.py`.
- The old `hand_gesture_cnn/` and `AI_HCI/` directories may still contain leftover, non-code cruft not carried over by the restructure: `AI_HCI/legacy/` (confirmed macOS AppleDouble metadata junk, not real files) and `AI_HCI/utils.zip` (14MB, unclear purpose). Neither is referenced by anything in `app/`; both are left for manual cleanup rather than deleted sight-unseen. `AI_HCI/.venv` and `AI_HCI/.aihci` (already-stale virtualenvs referencing a since-renamed path) **were** deleted, as part of the venv consolidation below.
- **Venv consolidation (2026-07):** the project used to need up to four separate virtualenvs (root `.venv`, root `.modeltrain`, plus `AI_HCI/.venv`/`AI_HCI/.aihci`) because a GUI-enabled OpenCV build was assumed to conflict with PyQt5's Qt runtime. Verified empirically that the OpenCV build in use has a WIN32UI GUI backend, not Qt — no conflict exists. `.modeltrain`, `AI_HCI/.venv`, and `AI_HCI/.aihci` were deleted; the single root `.venv` (now with full `opencv-python` instead of `opencv-python-headless`) runs everything. See §3.
