import os
import sys

from dotenv import load_dotenv

load_dotenv()

REQUIRED_ENV_VARS = ["MODEL_PATH"]
missing_vars = [var for var in REQUIRED_ENV_VARS if not os.environ.get(var)]
if missing_vars:
    raise RuntimeError(
        f"Missing required environment variable(s): {', '.join(missing_vars)}. "
        "Copy .env.example to .env and fill in the paths."
    )

MODEL_PATH = os.environ["MODEL_PATH"]

# Import GestureWorker (which pulls in torch) before touching the DLL
# search path for VLC below. torch's own DLL loading on Windows is
# sensitive to search-order conflicts with VLC's plugin directory --
# torch must resolve its DLLs first.
from app.gesture_worker import GestureWorker

vlc_path = os.environ.get("VLC_PATH", r"C:\Program Files\VideoLAN\VLC")

if os.path.exists(vlc_path):
    # python-vlc needs libvlc on the DLL search path / PATH *before* it's
    # imported -- this must run before app.ui.video_player (which imports
    # `vlc` at module load time) is imported below.
    os.add_dll_directory(vlc_path)
    os.environ['PATH'] = vlc_path + os.pathsep + os.environ['PATH']

from app.ui.video_player import start_video_player


def main():
    app, player = start_video_player()
    worker = GestureWorker(player, MODEL_PATH)
    worker.trigger_play_pause.connect(player.play_pause_video)
    worker.frame_ready.connect(player.update_ai_hci_preview)
    worker.start()

    # Ensure thread closes gracefully if the player GUI window is closed
    app.aboutToQuit.connect(worker.stop)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
