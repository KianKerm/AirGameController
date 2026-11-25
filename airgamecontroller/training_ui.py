"""Record, train, and evaluate custom gesture models from the desktop."""

from functools import partial

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from airgamecontroller.camera import Camera, RESULT_TIMEOUT_MS, now_ms
from airgamecontroller.custom_models import local_data, model_identifier, model_path, restore_model
from airgamecontroller.pose_classifier import MIN_SAMPLES, NEUTRAL, SIDES
from airgamecontroller.training import evaluate, record_sample, train


class CaptureDialog(QDialog):
    def __init__(self, parent, camera, folder, label, count, policy):
        super().__init__(parent)
        self.setWindowTitle(f"Capture {label}")
        self.resize(680, 500)
        self.camera = camera
        self.folder = folder
        self.label = label
        self.policy = policy
        self.targets = {policy: count}
        if policy == "either":
            self.targets = {"left": count // 2, "right": count - count // 2}
        self.captured = dict.fromkeys(self.targets, 0)
        self.last_capture = -1000
        self.displayed_at = None
        self.snapshot = None
        self.capture_blocker = "Wait for the camera to start."

        self.preview = QLabel("Waiting for camera")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.preview.setMinimumHeight(260)
        self.status = QLabel("Show one fully visible hand.")
        self.status.setWordWrap(True)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.capture = QPushButton("Capture")
        self.capture.clicked.connect(self.save)
        close = QPushButton("Done")
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(self.capture)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.error)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(30)

    def refresh(self):
        snapshot, status = self.camera.snapshot()
        self.snapshot = None
        if not snapshot or now_ms() - snapshot[0] > RESULT_TIMEOUT_MS:
            self.preview.setText("Waiting for camera")
            self.status.setText(status)
            self.capture_blocker = f"No fresh camera frame. {status}"
            return
        timestamp, rgb, hand = snapshot
        if timestamp != self.displayed_at:
            self.displayed_at = timestamp
            pixels = rgb[:, ::-1].copy()
            height, width, _ = pixels.shape
            image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888)
            self.preview.setPixmap(QPixmap.fromImage(image).scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        progress = " | ".join(f"{side.title()} {self.captured[side]}/{limit}"
                              for side, limit in self.targets.items())
        expected = next((side for side, limit in self.targets.items() if self.captured[side] < limit), None)
        if expected is None:
            self.capture_blocker = "All requested samples are saved. Click Done to close."
            self.status.setText(f"{progress} | Finished")
        elif hand is None:
            self.capture_blocker = f"Show only your {expected} hand, fully visible inside the frame."
            self.status.setText(f"{progress} | No usable hand detected")
        elif hand[0] != expected:
            self.capture_blocker = f"Detected your {hand[0]} hand. Show your {expected} hand instead."
            self.status.setText(f"{progress} | Waiting for your {expected} hand")
        elif timestamp - self.last_capture < 650:
            self.capture_blocker = "Change the angle or distance slightly before the next capture."
            self.status.setText(f"{progress} | Change the angle or distance slightly")
        else:
            self.status.setText(f"{progress} | Ready to capture")
            self.snapshot = snapshot

    def save(self):
        if self.snapshot is not None and now_ms() - self.snapshot[0] > RESULT_TIMEOUT_MS:
            self.refresh()
        if self.snapshot is None:
            self.error.setText(self.capture_blocker)
            return
        timestamp, rgb, (side, points) = self.snapshot
        try:
            record_sample(self.folder, self.label, rgb[:, :, ::-1].copy(), points, side, self.policy)
        except (OSError, ValueError, RuntimeError) as error:
            self.error.setText(str(error))
            return
        self.error.clear()
        self.captured[side] += 1
        self.last_capture = timestamp
        self.refresh()

    def done(self, result):
        self.timer.stop()
        self.camera.stop()
        self.camera.thread.join(timeout=0.3)
        super().done(result)


class TrainingJob(QThread):
    report = Signal(str, bool)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task

    def run(self):
        try:
            result = self.task()
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            self.report.emit(str(error), False)
        else:
            self.report.emit(result, True)


class TrainingPage(QWidget):
    models_changed = Signal()

    def __init__(self, camera_index, play_camera_active, data_root=None):
        super().__init__()
        self.camera_index = camera_index
        self.play_camera_active = play_camera_active
        self.data_root = data_root if data_root is not None else local_data()
        self.capture_camera = None
        self.job = None

        names = QFormLayout()
        self.profile = QLineEdit("test")
        self.holdout = QLineEdit("test-eval")
        self.label = QLineEdit()
        self.label.setPlaceholderText("Example: pinch or none for neutral")
        self.policy = QComboBox()
        for option in ("either", "left", "right"):
            self.policy.addItem(option.title(), option)
        self.count = QSpinBox()
        self.count.setRange(MIN_SAMPLES, 100)
        self.count.setValue(10)
        self.augmentation = QComboBox()
        self.augmentation.addItem("None", "none")
        self.augmentation.addItem("Basic (in-plane rotations)", "basic")
        self.augmentation.addItem("Viewpoint (three-axis rotations)", "viewpoint")
        self.augmentation.setCurrentIndex(1)
        self.mirror = QComboBox()
        self.mirror.addItem("Use captured hands", None)
        for side in SIDES:
            self.mirror.addItem(f"Mirror from {side} (experimental)", side)
        for title, widget in (
            ("Training profile", self.profile), ("Holdout profile", self.holdout),
            ("Capture label", self.label), ("Capture hand", self.policy),
            ("Captures per session", self.count), ("Augmentation", self.augmentation),
            ("Hand matching", self.mirror),
        ):
            names.addRow(title, widget)

        layout = QVBoxLayout(self)
        layout.addLayout(names)
        self.buttons = []
        for actions in (
            (("Capture training samples", partial(self.capture, False)),
             ("Capture holdout samples", partial(self.capture, True))),
            (("Train model", self.train_model), ("Evaluate holdout", self.evaluate_model),
             ("Restore previous model", self.restore)),
        ):
            row = QHBoxLayout()
            for label, action in actions:
                button = QPushButton(label)
                button.clicked.connect(action)
                row.addWidget(button)
                self.buttons.append(button)
            layout.addLayout(row)
        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText("Training time, evaluation scores, and model status appear here.")
        layout.addWidget(self.results, 1)

    def profiles(self):
        name = model_identifier(self.profile.text())
        holdout = model_identifier(self.holdout.text())
        if name == holdout:
            raise ValueError("Use a different profile for fresh holdout captures.")
        return name, holdout

    def capture_active(self):
        return self.capture_camera is not None and self.capture_camera.thread.is_alive()

    def busy(self):
        return self.job is not None

    def capture(self, holdout):
        if self.play_camera_active() or self.capture_active():
            self.results.setPlainText("Stop the Play camera and wait for it to close before recording.")
            return
        try:
            train_name = model_identifier(self.profile.text())
            holdout_name = self.profiles()[1] if holdout else None
            label = model_identifier(self.label.text())
            policy = self.policy.currentData()
            if label == NEUTRAL and policy != "either":
                raise ValueError("Choose Either for neutral captures.")
            count = self.count.value()
            minimum = MIN_SAMPLES * (2 if policy == "either" else 1)
            if count < minimum:
                raise ValueError(f"Select at least {minimum} captures for {policy}.")
        except ValueError as error:
            self.results.setPlainText(str(error))
            return
        profile = holdout_name if holdout else train_name
        folder = self.data_root / "samples" / profile
        self.capture_camera = Camera(self.camera_index(), capture_landmarks=True)
        dialog = CaptureDialog(self, self.capture_camera, folder, label, count, policy)
        self.capture_camera.start()
        dialog.exec()
        self.results.setPlainText(f"Saved {sum(dialog.captured.values())} {label} captures to {profile}.")
        dialog.deleteLater()

    def run_job(self, title, task, refresh_models=False):
        if self.busy():
            return
        self.results.appendPlainText(title)
        for button in self.buttons:
            button.setEnabled(False)
        self.job = TrainingJob(task, self)
        self.job.report.connect(self.show_report)
        if refresh_models:
            self.job.report.connect(self.refresh_after_success)
        self.job.finished.connect(self.job_finished)
        self.job.start()

    def show_report(self, message, success):
        self.results.appendPlainText(message if success else f"Error: {message}")
        self.results.appendPlainText("")

    def refresh_after_success(self, _message, success):
        if success:
            self.models_changed.emit()

    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        for button in self.buttons:
            button.setEnabled(True)

    def train_model(self):
        try:
            name = model_identifier(self.profile.text())
        except ValueError as error:
            self.results.setPlainText(str(error))
            return
        mirror = self.mirror.currentData()
        model = model_path(self.data_root, name, mirror)
        task = partial(train, self.data_root / "samples" / name, model, mirror,
                       self.augmentation.currentData())
        self.run_job("Training on CPU...", task, refresh_models=True)

    def evaluate_model(self):
        try:
            name, holdout = self.profiles()
        except ValueError as error:
            self.results.setPlainText(str(error))
            return
        model = model_path(self.data_root, name, self.mirror.currentData())
        self.run_job("Evaluating fresh captures...", partial(evaluate, model, self.data_root / "samples" / holdout))

    def restore(self):
        try:
            name = model_identifier(self.profile.text())
            model = model_path(self.data_root, name, self.mirror.currentData())
            restore_model(model)
        except (OSError, ValueError) as error:
            self.results.setPlainText(str(error))
            return
        self.results.setPlainText(f"Restored the previous model for {name}. Restart Play preview to load it.")
        self.models_changed.emit()
