import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton,
                             QHBoxLayout, QVBoxLayout, QFileDialog, QStyle, QComboBox,
                             QLabel)
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QPixmap
import vlc

class VideoPlayer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Python Video Player")
        self.setGeometry(100, 100, 800, 600)

        # Playlist management
        self.playlist = []
        self.current_index = -1

        # Initialize VLC instance and player
        self.instance = vlc.Instance()
        self.mediaplayer = self.instance.media_player_new()

        self.init_ui()

    def init_ui(self):
        # Main widget and layout
        self.main_widget = QWidget(self)
        self.setCentralWidget(self.main_widget)
        main_layout = QVBoxLayout()

        # Video frame (where the video will render)
        self.video_frame = QWidget()
        self.video_frame.setStyleSheet("background-color: black;")
        main_layout.addWidget(self.video_frame)

        # Control panel layout
        control_layout = QHBoxLayout()

        # Open File Button
        self.btn_open = QPushButton("Open Files")
        self.btn_open.clicked.connect(self.open_files)
        control_layout.addWidget(self.btn_open)

        # Previous Button
        self.btn_prev = QPushButton()
        self.btn_prev.setIcon(self.style().standardIcon(QStyle.SP_MediaSkipBackward))
        self.btn_prev.clicked.connect(self.prev_video)
        control_layout.addWidget(self.btn_prev)

        # Play/Pause Button
        self.btn_play = QPushButton()
        self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_play.clicked.connect(self.play_pause_video)
        control_layout.addWidget(self.btn_play)

        # Next Button
        self.btn_next = QPushButton()
        self.btn_next.setIcon(self.style().standardIcon(QStyle.SP_MediaSkipForward))
        self.btn_next.clicked.connect(self.next_video)
        control_layout.addWidget(self.btn_next)

        # Gesture recognition method dropdown
        self.combo_gesture_method = QComboBox()
        for value, label in [(0, 'CNN'), (1, 'MediaPipe')]:
            self.combo_gesture_method.addItem(label, value)
        self.combo_gesture_method.currentIndexChanged.connect(self._on_gesture_method_changed)
        control_layout.addWidget(self.combo_gesture_method)

        main_layout.addLayout(control_layout)

        # AI-HCI preview panel: shows the MediaPipe engine's camera feed
        # (hand landmarks, HUD, drawing/keyboard canvas) baked into the
        # frame it emits. Hidden while CNN mode is selected -- CNN mode
        # has no visual feedback, same as before this panel existed.
        self.ai_hci_preview = QLabel()
        self.ai_hci_preview.setFixedHeight(300)
        self.ai_hci_preview.setStyleSheet("background-color: black;")
        self.ai_hci_preview.setScaledContents(True)
        self.ai_hci_preview.setVisible(False)
        main_layout.addWidget(self.ai_hci_preview)

        self.main_widget.setLayout(main_layout)

        # Platform-specific handle for VLC rendering
        if sys.platform.startswith('linux'):
            self.mediaplayer.set_xwindow(int(self.video_frame.winId()))
        elif sys.platform == "win32":
            self.mediaplayer.set_hwnd(int(self.video_frame.winId()))
        elif sys.platform == "darwin":
            self.mediaplayer.set_nsobject(int(self.video_frame.winId()))

    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Open Video Files", "", "Video Files (*.mp4 *.avi *.mkv *.mov)")
        if files:
            self.playlist = files
            self.current_index = 0
            self.play_current_video()

    def play_current_video(self):
        if 0 <= self.current_index < len(self.playlist):
            video_path = self.playlist[self.current_index]
            media = self.instance.media_new(video_path)
            self.mediaplayer.set_media(media)
            self.mediaplayer.play()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def play_pause_video(self):
        if not self.playlist:
            return

        if self.mediaplayer.is_playing():
            self.mediaplayer.pause()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        else:
            self.mediaplayer.play()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def next_video(self):
        if self.playlist and self.current_index < len(self.playlist) - 1:
            self.current_index += 1
            self.play_current_video()

    def prev_video(self):
        if self.playlist and self.current_index > 0:
            self.current_index -= 1
            self.play_current_video()

    def get_gesture_model_id(self):
        return self.combo_gesture_method.currentData()

    def _on_gesture_method_changed(self, _index):
        self.ai_hci_preview.setVisible(self.get_gesture_model_id() == 1)

    def update_ai_hci_preview(self, qimage):
        self.ai_hci_preview.setPixmap(QPixmap.fromImage(qimage))


def start_video_player():
    app = QApplication(sys.argv)
    player = VideoPlayer()
    player.show()
    # sys.exit(app.exec_())
    return app, player  # Return the app and player for further use if needed

if __name__ == '__main__':
    app = QApplication(sys.argv)
    player = VideoPlayer()
    player.show()
    sys.exit(app.exec_())
