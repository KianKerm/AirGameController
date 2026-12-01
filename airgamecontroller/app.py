"""AirGameController Windows desktop app."""

import argparse
from pathlib import Path
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QPushButton, QSizePolicy, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

from airgamecontroller.bindings import BindingsWorkspace
from airgamecontroller.camera import Camera, CustomPrediction, MODEL_ASSET, RESULT_TIMEOUT_MS, now_ms, smoke_recognition
from airgamecontroller.controls import GameControls, HOTKEY_TEXT, StopEventFilter, WindowsInput
from airgamecontroller.custom_models import available_models, local_data, read_model
from airgamecontroller.profiles_ui import ModelsPage, confirm_deletion
from airgamecontroller.training_ui import TrainingPage
from airgamecontroller.user_data import delete_all_data
from airgamecontroller.gesture_keys import gesture_scores


PAGES = ("Play", "Models/Profiles", "Gestures", "Bindings", "Settings")

class MainWindow(QMainWindow):
    def __init__(self, platform=None, bindings_path=None, model_root=None):
        super().__init__()
        self.setWindowTitle("AirGameController")
        self.setWindowIcon(QIcon(str(MODEL_ASSET.parent / "airgamecontroller" / "assets" / "app.ico")))
        self.resize(960, 620)

        self.platform = WindowsInput() if platform is None else platform
        self.controls = GameControls(self.platform)
        self.camera = None
        self.model_root = model_root if model_root is not None else local_data() / "models"
        self.displayed_at = None
        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 15)

        self.bindings = BindingsWorkspace(self.model_root, bindings_path)
        self.bindings.changed.connect(self.disarm)
        self.navigation = QListWidget()
        self.navigation.setFixedWidth(150)
        self.navigation.addItems(PAGES)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.make_play_page())

        self.training = TrainingPage(self.camera_index.value, self.play_camera_active,
                                     data_root=self.model_root.parent)
        self.models = ModelsPage(self.model_root.parent, self.data_busy)
        self.models.changed.connect(self.refresh_user_data)
        self.training.data_changed.connect(self.refresh_user_data)
        self.pages.addWidget(self.models)
        self.pages.addWidget(self.training)
        self.pages.addWidget(self.bindings)

        settings = QWidget()
        settings_layout = QFormLayout(settings)
        settings_layout.addRow("Camera device index", self.camera_index)
        settings_layout.addRow("Emergency stop", QLabel(HOTKEY_TEXT))
        reset = QPushButton("Delete all user data")
        reset.clicked.connect(self.reset_user_data)
        settings_layout.addRow(reset)
        self.pages.addWidget(settings)

        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.addWidget(self.navigation)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(content)
        self.statusBar().showMessage(self.controls.status)

        self.hwnd = int(self.winId())
        self.stop_filter = StopEventFilter(self.hwnd, self.emergency_stop)
        self.hotkey_ready = self.platform.register_stop(self.hwnd)
        if self.hotkey_ready:
            QApplication.instance().installNativeEventFilter(self.stop_filter)
        else:
            self.arm_button.setEnabled(False)
            self.arm_button.setToolTip(f"{HOTKEY_TEXT} is unavailable. Close any app using it and reopen.")

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.update_play)
        self.timer.start(20)

    def data_busy(self):
        return self.play_camera_active() or self.training.capture_active() or self.training.busy()

    def refresh_user_data(self):
        self.refresh_models()
        self.bindings.refresh_models()
        self.training.refresh_profiles()
        self.models.refresh()

    def reset_user_data(self):
        if self.data_busy():
            self.statusBar().showMessage("Stop the camera and wait for training before resetting the app.")
            return
        if not confirm_deletion(
            self, "Delete all user data?",
            "This permanently deletes all custom models, profiles, captures, training data, and "
            "keyboard and mouse bindings. It resets the app to its defaults and cannot be undone.",
        ):
            return
        self.disarm()
        try:
            delete_all_data(self.model_root.parent)
        except (OSError, ValueError) as error:
            self.refresh_user_data()
            self.statusBar().showMessage(f"Reset could not finish: {error}")
            return
        self.training.reset()
        self.camera = None
        self.displayed_at = None
        self.camera_index.setValue(0)
        self.target.setCurrentIndex(0)
        self.preview.setText("Camera stopped")
        self.camera_status.setText("Camera stopped")
        self.gestures.setText("No hands detected")
        self.models.status.clear()
        self.refresh_user_data()
        self.statusBar().showMessage("User data deleted. Defaults restored.")

    def make_play_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.camera_button = QPushButton("Start camera")
        self.camera_button.clicked.connect(self.toggle_camera)
        self.target = QComboBox()
        self.target.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.target.setMinimumContentsLength(16)
        refresh = QPushButton("Refresh windows")
        refresh.clicked.connect(self.refresh_windows)
        self.arm_button = QPushButton("Output off")
        self.arm_button.setCheckable(True)
        self.arm_button.clicked.connect(self.toggle_arm)
        self.target.currentIndexChanged.connect(self.disarm)
        for widget in (self.camera_button, self.target, refresh, self.arm_button):
            controls.addWidget(widget)
        layout.addLayout(controls)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Recognition model"))
        self.model_picker = QComboBox()
        self.model_picker.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model_picker.currentIndexChanged.connect(self.disarm)
        self.refresh_models_button = QPushButton("Refresh models")
        self.refresh_models_button.clicked.connect(self.refresh_models)
        model_row.addWidget(self.model_picker, 1)
        model_row.addWidget(self.refresh_models_button)
        layout.addLayout(model_row)

        self.preview = QLabel("Camera stopped")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(270)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.preview.setStyleSheet("QLabel { background: #161a21; color: white; }")
        layout.addWidget(self.preview, 1)
        self.gestures = QLabel("No hands detected")
        self.camera_status = QLabel("Camera stopped")
        self.camera_status.setWordWrap(True)
        self.key_status = QLabel("Inputs down: none")
        for label in (self.gestures, self.key_status, self.camera_status):
            layout.addWidget(label)
        self.refresh_windows()
        self.refresh_models()
        return page

    def refresh_windows(self):
        preferred = self.target.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItem("Select program window", None)
        for title, target in self.platform.windows():
            self.target.addItem(title, target)
        index = self.target.findData(preferred)
        self.target.setCurrentIndex(max(index, 0))
        self.target.blockSignals(False)
        if preferred is not None and index < 0:
            self.controls.disarm("Output off: selected program unavailable")
            self.statusBar().showMessage(self.controls.status)

    def refresh_models(self):
        selected = self.model_picker.currentData()
        self.model_picker.blockSignals(True)
        self.model_picker.clear()
        self.model_picker.addItem("Built-in gestures", None)
        for label, path in available_models(self.model_root):
            self.model_picker.addItem(f"Custom: {label}", str(path))
        index = self.model_picker.findData(selected)
        self.model_picker.setCurrentIndex(max(index, 0))
        self.model_picker.blockSignals(False)

    def play_camera_active(self):
        return self.camera is not None and self.camera.thread.is_alive()

    def toggle_camera(self):
        if self.training.capture_active():
            self.statusBar().showMessage("Wait for the capture camera to stop before starting Play.")
            return
        if self.camera and self.camera.thread.is_alive():
            self.disarm()
            self.camera.stop()
            self.camera_button.setEnabled(False)
            self.camera_status.setText("Stopping camera...")
            return
        self.disarm()
        selected = self.model_picker.currentData()
        classifier = None
        if selected:
            try:
                classifier, _ = read_model(Path(selected))
            except (OSError, ValueError) as error:
                self.camera = None
                self.preview.setText("Custom model could not be opened")
                self.camera_status.setText(str(error))
                return
        self.displayed_at = None
        self.camera = Camera(self.camera_index.value(), classifier=classifier)
        self.camera_button.setText("Stop camera")
        self.camera_index.setEnabled(False)
        self.model_picker.setEnabled(False)
        self.refresh_models_button.setEnabled(False)
        self.camera.start()

    def latest_result(self, timestamp):
        if not self.camera or self.camera.stop_requested.is_set():
            return None
        snapshot, _ = self.camera.snapshot()
        if snapshot and timestamp - snapshot[0] <= RESULT_TIMEOUT_MS:
            return snapshot
        return None

    def toggle_arm(self):
        if self.controls.target:
            self.disarm()
            return
        timestamp = now_ms()
        if not self.hotkey_ready or not self.latest_result(timestamp):
            self.statusBar().showMessage("Start the camera and wait for recognition before enabling output.")
            return
        try:
            bindings = self.bindings.for_model(self.model_picker.currentData(), self.camera.classifier)
            self.controls.arm(self.target.currentData(), bindings)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            self.statusBar().showMessage(str(error))

    def disarm(self):
        self.controls.disarm()
        self.statusBar().showMessage(self.controls.status)

    def emergency_stop(self):
        self.controls.disarm(f"Output off: {HOTKEY_TEXT}")
        self.statusBar().showMessage(self.controls.status)

    def update_play(self):
        timestamp = now_ms()
        snapshot = self.latest_result(timestamp)
        result = snapshot[2] if snapshot is not None else None
        previous_status = self.controls.status
        scores = result.scores() if isinstance(result, CustomPrediction) else gesture_scores(result)
        self.controls.tick(scores if result is not None else None, timestamp)
        if self.controls.status != previous_status or self.controls.target:
            self.statusBar().showMessage(self.controls.status)
        enabled = self.controls.target is not None
        self.arm_button.setChecked(enabled)
        self.arm_button.setText("Output on" if enabled else "Output off")
        keys = ", ".join(sorted(self.controls.keys.held)) or "none"
        self.key_status.setText(f"Inputs down: {keys}")
        if self.camera is None:
            return
        _, status = self.camera.snapshot()
        alive = self.camera.thread.is_alive()
        self.camera_status.setText("Stopping camera..." if alive and self.camera.stop_requested.is_set() else status)
        if not alive:
            self.camera_button.setText("Start camera")
            self.camera_button.setEnabled(True)
            self.camera_index.setEnabled(True)
            self.model_picker.setEnabled(True)
            self.refresh_models_button.setEnabled(True)
        if snapshot is None:
            self.preview.setText("Waiting for camera frames" if alive else "Camera stopped")
            self.gestures.setText("No current gesture")
            return
        captured_at, rgb, result = snapshot
        if self.displayed_at == captured_at:
            return
        self.displayed_at = captured_at
        pixels = rgb[:, ::-1].copy()
        height, width, _ = pixels.shape
        image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888)
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))
        if isinstance(result, CustomPrediction):
            labels = [
                f"{hand.side.title()}: {hand.label} ({hand.confidence:.0%} match)"
                if hand.label is not None else f"{hand.side.title()}: Neutral / unknown"
                for hand in result.hands
            ]
            self.gestures.setText("  |  ".join(labels) or "No hands detected")
            return
        labels = []
        for hand, categories in zip(result.handedness, result.gestures):
            side = hand[0].category_name if hand else "Hand"
            gesture = categories[0] if categories else None
            if gesture and gesture.category_name not in ("", "None"):
                name = gesture.category_name.replace("_", " ")
                labels.append(f"{side}: {name} ({gesture.score:.0%})")
            else:
                labels.append(f"{side}: No recognized gesture")
        self.gestures.setText("  |  ".join(labels) or "No hands detected")

    def closeEvent(self, event):
        if self.training.busy():
            self.statusBar().showMessage("Wait for training or evaluation to finish before closing.")
            event.ignore()
            return
        self.timer.stop()
        self.controls.disarm()
        if self.hotkey_ready:
            QApplication.instance().removeNativeEventFilter(self.stop_filter)
            self.platform.unregister_stop(self.hwnd)
        if self.camera:
            self.camera.stop()
            self.camera.thread.join(timeout=0.3)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="AirGameController Windows desktop app.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify navigation and bundled recognition.")
    parser.add_argument("--smoke-model", type=Path, help="Also verify a custom model in the local model directory.")
    args = parser.parse_args()
    if args.smoke_model is not None and not args.smoke_test:
        parser.error("--smoke-model requires --smoke-test.")
    if args.smoke_test:
        smoke_recognition()

    app = QApplication([sys.argv[0]])
    window = MainWindow()
    if args.smoke_model is not None:
        model_path = args.smoke_model.resolve()
        index = window.model_picker.findData(str(model_path))
        if index < 1:
            parser.exit(1, f"Custom smoke model was not discovered: {model_path}\n")
        classifier, _ = read_model(model_path)
        label, sides = next((label, sides) for label, sides in classifier.examples.items() if label != "none")
        side, poses = next(iter(sides.items()))
        if side in ("left", "right") and classifier.predict(poses[0, 0], side) != label:
            parser.exit(1, "Custom smoke model did not recognize its known pose.\n")
        window.model_picker.setCurrentIndex(index)
    window.show()

    if args.smoke_test:
        def check_shell():
            if window.windowIcon().pixmap(32, 32).isNull():
                app.exit(1)
                return
            for row in range(len(PAGES)):
                window.navigation.setCurrentRow(row)
                if window.pages.currentIndex() != row:
                    app.exit(1)
                    return
            print("AirGameController desktop and MediaPipe smoke test passed.", flush=True)
            window.close()

        QTimer.singleShot(0, check_shell)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
