"""
handwriting_recognizer.py

Reads a rendered air-written stroke image directly via a local vision LLM
(moondream, through the shared LLMClient -- see modules/voice/llm_client.py)
instead of OCR. LLMClient is the only module allowed to talk to Ollama
directly (Developer Bible Architectural Constraint); this module never
imports ollama itself.

Setup: `ollama pull moondream` (one-time, requires Ollama installed and
`ollama serve` running).
"""

import cv2

from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)

_PROMPT = (
    "This image contains a single handwritten word drawn in the air by a "
    "fingertip tracker. Read and return ONLY the word/text you see, "
    "nothing else."
)


def is_available(llm_client):
    return llm_client is not None and llm_client.is_available()


def recognize(image, llm_client):
    """
    Parameters
    ----------
    image : numpy.ndarray (BGR or grayscale)
    llm_client : modules.voice.llm_client.LLMClient

    Returns
    -------
    str or None
        Recognized text, or None if the vision LLM is unavailable or
        recognition failed.
    """
    if not is_available(llm_client):
        log.warning(
            "vision LLM not available -- check `ollama pull moondream` / `ollama serve`"
        )
        return None

    try:
        success, buf = cv2.imencode(".png", image)
        if not success:
            return None

        text = llm_client.send_image_prompt(_PROMPT, buf.tobytes())
        text = (text or "").strip()
        return text if text and not text.startswith("(") else None
    except Exception:
        log.exception("handwriting recognition failed")
        return None
