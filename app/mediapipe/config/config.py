"""
config.py

Single import point for the configuration layer. Existing code across the
project uses `from config.config import *`, so this module re-exports
everything from paths.py and constants.py.
"""

from app.mediapipe.config.paths import *  # noqa: F401,F403
from app.mediapipe.config.constants import *  # noqa: F401,F403
