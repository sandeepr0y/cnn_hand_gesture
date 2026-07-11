# Setup Guide — installing CNNHANDGESTURE on a new PC

This covers getting the app running on a machine that has never had it installed before. It targets **Windows 10/11** — the app relies on Windows-specific behavior in a few places (VLC's DLL search path, the default SAPI5 text-to-speech voice), and that's the only platform this has been tested on.

---

## 1. Prerequisites

Install these first, in any order:

| Requirement | Why | Get it from |
|---|---|---|
| **Python 3.11+** (tested on 3.14.4) | Runs everything | [python.org](https://www.python.org/downloads/) — check "Add python.exe to PATH" during install |
| **VLC Media Player** | The video player embeds VLC's playback engine | [videolan.org](https://www.videolan.org/vlc/) — default install location works out of the box |
| **A webcam** | Both gesture backends need one | Built-in laptop camera or any USB webcam |
| **Git** (optional) | To clone the repo | [git-scm.com](https://git-scm.com/) — or just copy the project folder some other way |
| **Ollama** | Powers MediaPipe mode's Voice sub-mode and Keyboard sub-mode's word-reading/spelling-correction | [ollama.com](https://ollama.com/download) — only needed if you'll use those two sub-modes; CNN mode and MediaPipe's Mouse/Drawing sub-modes work fine without it |

You do **not** need a GPU. `requirements.txt` points at a CUDA build of PyTorch for machines that have an NVIDIA GPU, but everything here has been verified running CPU-only (`torch 2.12.1+cpu`) — it's slower to train a CNN from scratch on CPU, but running the already-trained app is not GPU-bound.

---

## 2. Get the code

```powershell
git clone <your-repo-url> cnnhandgesture
cd cnnhandgesture
```

(Or copy the project folder some other way — e.g. a zip, a USB drive. Everything needed is inside it: source code, and all the trained model files (`models/*.pth`, `app/mediapipe/models/*.pkl`, `*.task`) are already checked into the repo — there's no separate model-download step.)

---

## 3. Create the one virtual environment

The whole project — the app itself, CNN training tools, MediaPipe data-collection tools — runs from a single environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(`(.venv)` should appear at the start of your prompt once activated. If PowerShell blocks the activation script with an execution-policy error, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry.)

This installs PyTorch, PyQt5, MediaPipe, scikit-learn, OpenCV, and everything else — one `pip install`, nothing else to run separately.

---

## 4. Configure the `.env` file

```powershell
copy .env.example .env
```

Open `.env` in any text editor and set:

```
MODEL_PATH=C:\path\to\cnnhandgesture\models\cnn_gesture_model_new.pth
```

— replace with the **actual absolute path** to that file on this machine (this is the one thing that can't be a relative path, since the CNN backend loads it before anything else). If VLC isn't installed at the default `C:\Program Files\VideoLAN\VLC`, also set:

```
VLC_PATH=D:\wherever\you\installed\VLC
```

Nothing else needs to go in `.env` — the MediaPipe backend finds its own model files automatically relative to its own folder.

---

## 5. Set up Ollama (skip if you won't use Voice or Keyboard mode)

```powershell
ollama pull gemma2:2b
ollama pull moondream
```

These download once (a few GB total) and then run fully offline. Make sure the Ollama service is running before you use Voice or Keyboard mode — the installer usually sets it up to run automatically in the background; if not, run `ollama serve` in its own terminal window and leave it open.

---

## 6. Check webcam permissions

Windows can block apps from using the camera at the OS level, separately from anything Python does. If the app opens but the MediaPipe preview panel stays black: **Settings → Privacy & security → Camera** → make sure "Camera access" and "Let desktop apps access your camera" are both on.

---

## 7. Run it

```powershell
python main.py
```

from the repo root, with `.venv` activated. A window titled "Python Video Player" should open. Click **Open Files** to load a video, and use the dropdown to pick **CNN** or **MediaPipe** — see `USER_GUIDE.md` for how to actually use each mode.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError` on startup | `.venv` isn't activated, or `pip install -r requirements.txt` didn't finish — re-run step 3 |
| `RuntimeError: Missing required environment variable(s): MODEL_PATH` | `.env` doesn't exist or `MODEL_PATH` isn't set — redo step 4 |
| Window opens but crashes / VLC video area stays black | `VLC_PATH` in `.env` doesn't point at a real VLC install — check where VLC actually installed and update it |
| MediaPipe preview panel is black / no hand detected ever | Check Windows camera privacy settings (step 6); also confirm no other app (Zoom, Teams, another instance of this app) is already holding the webcam |
| Voice mode never replies / Keyboard mode never types anything | Ollama isn't running, or the two models weren't pulled — redo step 5, and confirm with `ollama list` that both `gemma2:2b` and `moondream` show up |
| `cv2.imshow`-based tools (`app/mediapipe/dataset_tools/*.py`) fail with a "Rebuild the library with Windows, GTK+..." error | Something reinstalled `opencv-python-headless` over the full `opencv-python` build — run `pip install opencv-python` again inside the activated `.venv` |
| CNN mode never triggers Play/Pause | Make sure your hand is inside the camera's center square (that's the only region the CNN backend looks at), and that you're making the L-Shape or Thumb pose specifically — the other 8 poses it can recognize aren't wired to any action |
