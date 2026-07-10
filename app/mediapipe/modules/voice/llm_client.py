"""
llm_client.py

Unified interface between the application and a local Ollama model. The
rest of the application never talks to Ollama directly -- only this
module does (Developer Bible Architectural Constraint).
"""

from app.mediapipe.config.config import LLM_MODEL, LLM_TEMPERATURE, VISION_MODEL
from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)

try:
    import ollama
    _AVAILABLE = True
except ImportError:
    ollama = None
    _AVAILABLE = False


class LLMClient:

    def __init__(self, model=LLM_MODEL):
        self.model = model
        self._history = []

    def is_available(self):
        return _AVAILABLE

    def send_prompt(self, prompt):
        """
        Returns
        -------
        str
            The model's reply, or a friendly error string if Ollama isn't
            running / the model isn't pulled -- never raises.
        """
        if not _AVAILABLE:
            return "(LLM unavailable: `pip install ollama` and run `ollama serve`)"

        try:
            response = ollama.chat(
                model=self.model,
                messages=self._history + [{"role": "user", "content": prompt}],
                options={"temperature": LLM_TEMPERATURE},
            )
            reply = response["message"]["content"]

            self._history.append({"role": "user", "content": prompt})
            self._history.append({"role": "assistant", "content": reply})

            return reply
        except Exception as exc:
            log.exception("LLM request failed")
            return f"(LLM error: {exc})"

    def reset_context(self):
        self._history = []

    def send_image_prompt(self, prompt, image_bytes, model=VISION_MODEL):
        """
        Stateless vision request (does not touch conversation history) --
        used for one-shot image interpretation such as reading a drawn
        word off the Air Keyboard canvas.

        Returns
        -------
        str
            The model's reply, or a friendly error string if Ollama isn't
            running / the model isn't pulled -- never raises.
        """
        if not _AVAILABLE:
            return "(LLM unavailable: `pip install ollama` and run `ollama serve`)"

        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
            )
            return response["message"]["content"]
        except Exception as exc:
            log.exception("vision LLM request failed")
            return f"(Vision LLM error: {exc})"
