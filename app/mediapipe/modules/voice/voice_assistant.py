"""
voice_assistant.py

Speech interaction: auto-listen (streaming) -> Palm-A gesture stops
recording and submits it -> transcribe -> LLM -> (optional whitelisted
tool call) -> speak. Transcribe/LLM/speak runs on a background thread so
the camera/gesture loop keeps responding while a reply is being produced.

Session flow (see core/mode_manager.py + main.py):
  MODE_ENTERED(VOICE)        -> start_listening()   (auto, no gesture)
  STOP_LISTENING gesture     -> stop_and_submit()    (Palm-A)
  ACTIVATE_VOICE (re-trigger while already in VOICE) -> start_listening()
  MODE_EXITED(VOICE)         -> reset_session()

Conversation history (LLMClient._history) persists across every
start/stop round within one Voice-mode session, and is only cleared by
reset_session() on mode exit.
"""

import subprocess
import threading

import numpy as np

from app.mediapipe.config.config import (
    VOICE_SAMPLE_RATE,
    WHISPER_MODEL_SIZE,
    ENABLE_TTS,
)
from app.mediapipe.modules.voice.tools import try_execute_tool_call, TOOL_DESCRIPTIONS
from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)

try:
    import sounddevice as sd
    _MIC_AVAILABLE = True
except ImportError:
    sd = None
    _MIC_AVAILABLE = False

try:
    import pyttsx3
    _TTS_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    _TTS_AVAILABLE = False

_SYSTEM_PROMPT = (
    "You are a helpful voice assistant embedded in a desktop app. If the "
    "user's request matches one of these actions, reply with ONLY the "
    "matching TOOL line and nothing else:\n"
    f"{TOOL_DESCRIPTIONS}\n"
    "Otherwise reply normally in one or two short sentences."
)

STATE_IDLE = "IDLE"
STATE_LISTENING = "LISTENING"
STATE_PROCESSING = "PROCESSING"
STATE_SPEAKING = "SPEAKING"


class VoiceAssistant:

    def __init__(self, llm_client, event_manager=None):
        self.llm_client = llm_client
        self.events = event_manager
        self._whisper_model = None
        self._tts_engine = None

        self._state = STATE_IDLE
        self._stream = None
        self._audio_chunks = []
        self._buffer_lock = threading.Lock()

        if _TTS_AVAILABLE and ENABLE_TTS:
            try:
                self._tts_engine = pyttsx3.init()
            except Exception:
                log.warning("pyttsx3 failed to initialize, falling back to 'say'")
                self._tts_engine = None

    def _get_whisper(self):
        if self._whisper_model is None:
            try:
                from faster_whisper import WhisperModel
                self._whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu")
            except ImportError:
                log.warning("faster-whisper not installed -- `pip install faster-whisper`")
        return self._whisper_model

    def _emit_status(self, status):
        if self.events:
            self.events.emit("VOICE_STATUS_CHANGED", {"status": status})

    def _on_audio_chunk(self, indata, frames, time_info, status):
        with self._buffer_lock:
            self._audio_chunks.append(indata.copy())

    def start_listening(self):
        """Begin streaming microphone capture. No-op if already listening."""
        if self._state == STATE_LISTENING:
            return
        if not _MIC_AVAILABLE:
            log.warning("sounddevice not installed -- cannot record audio")
            return

        try:
            self._audio_chunks = []
            self._stream = sd.InputStream(
                samplerate=VOICE_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=self._on_audio_chunk,
            )
            self._stream.start()
            self._state = STATE_LISTENING
            self._emit_status("listening")
        except Exception:
            log.exception("failed to start microphone stream")
            self._state = STATE_IDLE

    def stop_and_submit(self):
        """
        Stop the current recording and process it (transcribe -> LLM ->
        speak) on a background thread. No-op if not currently listening.
        """
        if self._state != STATE_LISTENING:
            return

        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            log.exception("failed to stop microphone stream")
        self._stream = None

        with self._buffer_lock:
            chunks = self._audio_chunks
            self._audio_chunks = []

        audio = np.concatenate(chunks, axis=0).flatten() if chunks else None

        self._state = STATE_PROCESSING
        self._emit_status("processing")
        threading.Thread(target=self._process_and_speak, args=(audio,), daemon=True).start()

    def _process_and_speak(self, audio):
        try:
            transcript = self.transcribe(audio)
            log.info("voice transcript: %s", transcript)

            reply = self.process(transcript)
            log.info("voice reply: %s", reply)

            self._state = STATE_SPEAKING
            self._emit_status("speaking")
            self.speak(reply)
        except Exception:
            log.exception("voice processing pipeline failed")
        finally:
            self._state = STATE_IDLE
            self._emit_status("idle")

    def transcribe(self, audio):
        if audio is None:
            return ""

        model = self._get_whisper()
        if model is None:
            return ""

        try:
            segments, _ = model.transcribe(audio, language="en")
            return " ".join(segment.text for segment in segments).strip()
        except Exception:
            log.exception("transcription failed")
            return ""

    def process(self, transcript):
        """Send transcript to the LLM, handle a tool call if requested."""
        if not transcript:
            return "(nothing heard)"

        prompt = f"{_SYSTEM_PROMPT}\n\nUser: {transcript}"
        reply = self.llm_client.send_prompt(prompt)

        tool_result = try_execute_tool_call(reply)
        if tool_result is not None:
            return tool_result

        return reply

    def speak(self, text):
        if not text or not ENABLE_TTS:
            return

        if self._tts_engine is not None:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
                return
            except Exception:
                log.warning("pyttsx3 speak failed, falling back to 'say'")

        try:
            subprocess.run(["say", text], check=False)
        except Exception:
            log.exception("fallback TTS ('say') failed")

    def reset_session(self):
        """Called on Voice-mode exit: clears conversation history and any
        in-progress recording."""
        if self._state == STATE_LISTENING and self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        with self._buffer_lock:
            self._audio_chunks = []

        self._state = STATE_IDLE
        self.llm_client.reset_context()
