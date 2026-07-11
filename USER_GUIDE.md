# User Guide — using CNNHANDGESTURE

This is a plain-language guide to actually *using* the app once it's installed (see `SETUP.md` for installation). It assumes you already have it running.

---

## 1. What this app does

It's a video player you control with hand gestures instead of a mouse — but it can also take over your whole desktop (moving the cursor, drawing on screen, typing, or talking to a local AI assistant) if you switch it into its second mode. A webcam watches your hand; there's no touching the keyboard or mouse required once you're set up.

## 2. Starting the app

```
python main.py
```

run from the project folder, with the virtual environment activated. A window titled **"Python Video Player"** opens.

## 3. The main window

- **Open Files** — pick one or more video files to load into a playlist.
- **◀ / ▶** — previous / next video.
- **▶ / ⏸** — play/pause button (click it, or use a gesture — see below).
- **Dropdown (CNN / MediaPipe)** — picks which gesture-recognition system is active. You can switch between them any time, even mid-video.
- When **MediaPipe** is selected, a second panel appears showing your camera feed with your hand's tracked points drawn on it, plus a small heads-up display in the corner — this is your live feedback for whether a gesture is being recognized.

---

## 4. CNN mode

The simple one. Hold your hand up so it's inside the center of the camera frame (imagine a box in the middle of the picture — that's the only area it looks at), and make one of two poses:

- **L-Shape** (thumb and index finger held out at a right angle) → toggles Play/Pause
- **Thumb** (thumbs-up) → also toggles Play/Pause

Nothing else this mode recognizes is wired to an action — it's deliberately just the one control. Hold the pose steady; there's roughly a one-second cooldown between triggers so you don't accidentally toggle it twice.

---

## 5. MediaPipe mode

This mode is a whole separate interaction system with **four sub-modes** — Mouse, Drawing, Keyboard, and Voice — plus a neutral "Idle" state you start in. You switch between them with dedicated gestures, and **only one is ever active at a time**.

**The mode-switching gestures** (these work from Idle, and always mean the same thing no matter what):

| Gesture | Switches to |
|---|---|
| Mouse-mode gesture | **Mouse** — control the OS cursor |
| Drawing-mode gesture | **Drawing** — draw on a canvas overlay |
| Keyboard-mode gesture | **Keyboard** — write text in the air and have it typed |
| Voice-mode gesture | **Voice** — talk to a local AI assistant |
| Exit gesture | back to **Idle**, from any sub-mode |

**Important rule:** to go from one sub-mode straight to another (say, Mouse to Drawing), you have to perform the Exit gesture first to return to Idle, then the next sub-mode's gesture. You can't jump directly between two sub-modes. The one exception is Voice mode — see below.

**Safety net:** if you take your hand out of frame for more than about 2 seconds while in any sub-mode, the app automatically drops back to Idle on its own — so a drag or a drawing stroke can't get stuck active just because you moved your hand away.

The rest of this guide describes each sub-mode. Physical pose names (Palm, Fist, Index, etc.) refer to the specific hand shapes this installation was trained on — if you're not sure what one looks like, `app/mediapipe/dataset_tools/realtime_test.py` will show you its predicted name live on camera as you experiment.

### Mouse mode

Once active, the OS cursor follows your **wrist** continuously — you don't need to hold any particular pose just to move it, only for the actions below:

- **Palm** → scroll up
- **Down** → scroll down
- **Left Click** pose → left click
- **Right Click** pose → right click
- **Double Click** pose → double click
- **Drag Hold** pose → click-and-hold, drags for as long as you hold the pose, releases the instant you stop making it

### Drawing mode

A canvas overlay appears on top of your camera feed.

- **Index** (held) → draws a stroke that follows your fingertip; lift your finger to pause, extend it again to keep the same stroke going
- **Palm** (held) → erases wherever your hand is
- **L-Shape** → saves the current canvas as an image
- **Fist** → clears the canvas

### Keyboard mode

Works like Drawing mode, but what you draw gets read and typed instead of just displayed.

1. Hold **Index** and trace a word in the air with your fingertip, the same way you'd draw.
2. Perform **Palm** ("Enter") — this reads what you drew with a local AI model, fixes likely spelling mistakes, and types the corrected word immediately into whatever window has focus on your computer (a text editor, a browser, anything). Each Enter commits one word; do this after every word you write.
3. **Palm Moved** ("Backspace") deletes the word you just typed — for real, from whatever app you typed it into, not just from this tool's memory.
4. **Fist** ("Redo") brings back the word you just deleted with Backspace, if you didn't mean to remove it. This only works right after a Backspace — writing and Entering a new word clears that option.

There's no separate "submit the whole sentence" step — every word gets typed as soon as you Enter it.

### Voice mode

1. As soon as you enter this mode, the microphone starts listening automatically — no gesture needed to begin.
2. Just talk.
3. Perform **Palm** ("Stop Listening") when you're done speaking — this stops the recording, transcribes it, sends it to the local AI assistant, and speaks the reply back to you out loud. This happens in the background, so gesture recognition doesn't freeze up while you wait for the reply.
4. To ask a follow-up question **in the same conversation** (the assistant remembers what you already said), just perform the Voice-mode gesture again — this is the one exception to the "must return to Idle first" rule. Repeat steps 2–3 as many times as you like.
5. Perform the Exit gesture to actually leave Voice mode — this ends the conversation for good; starting Voice mode again after this begins a brand-new conversation with no memory of the last one.

---

## 6. Tips for getting reliably recognized

- Keep your hand fully inside the frame, reasonably well lit, and not overlapping your face or other clutter.
- Hold a pose steady for about half a second before expecting a one-shot action (click, mode switch, etc.) to fire — the system deliberately waits for a few consecutive confident readings before acting, so a fleeting, in-between hand shape doesn't trigger something by accident.
- Only one hand is tracked at a time. If gestures stop responding, check that your hand (and only one hand) is clearly visible to the camera.
- If a gesture consistently doesn't register the way you expect, that specific pose may need to be re-collected and the model retrained — see `app/mediapipe/GESTURE_GUIDE.txt` section 7.
