"""
event_manager.py

Minimal synchronous publish/subscribe hub used so mode_manager, hud, and
logging can react to application events without importing each other
directly.
"""

from collections import defaultdict

from app.mediapipe.utils.logger import get_logger

log = get_logger(__name__)


class EventManager:

    def __init__(self):
        self._subscribers = defaultdict(list)

    def subscribe(self, event_name, callback):
        self._subscribers[event_name].append(callback)

    def unsubscribe(self, event_name, callback):
        if callback in self._subscribers[event_name]:
            self._subscribers[event_name].remove(callback)

    def emit(self, event_name, payload=None):
        log.info("event: %s payload=%s", event_name, payload)
        for callback in list(self._subscribers.get(event_name, [])):
            try:
                callback(payload)
            except Exception:
                log.exception("event subscriber for %s failed", event_name)
