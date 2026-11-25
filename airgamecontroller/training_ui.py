"""Record, train, and evaluate custom gesture models from the desktop."""

from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from airgamecontroller.camera import Camera, RESULT_TIMEOUT_MS, now_ms
from airgamecontroller.custom_models import (
    available_models, delete_model, local_data, model_identifier, model_path, read_model, remove_generated, restore_model,
)
from airgamecontroller.pose_classifier import MIN_SAMPLES, NEUTRAL, SIDES
from airgamecontroller.training import delete_gesture_samples, record_sample, sample_counts, sample_records, train


class CaptureDialog(QDialog):
    def __init__(self, parent, camera, folders, label, count, policy):
        super().__init__(parent)
        self.setWindowTitle(f"Capture {label}")
        self.resize(680, 500)
        self.camera = camera
        holdout_count = max(6, 2 * ((count + 3) // 4)) if policy == "either" else max(3, (count + 1) // 2)
        self.steps = (("Training", folders[0], count), ("Holdout", folders[1], holdout_count))
        self.step = 0
        self.label = label
        self.policy = policy
        self.saved = [0, 0]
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
        self.capture.setDefault(True)
        self.space_capture = QShortcut(QKeySequence("Space"), self)
        self.space_capture.activated.connect(self.save)
        self.next_button = QPushButton()
        self.next_button.setAutoDefault(False)
        self.next_button.clicked.connect(self.advance)
        close = QPushButton("Cancel")
        close.setAutoDefault(False)
        close.clicked.connect(self.reject)
        self.step_heading = QLabel()
        self.step_heading.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.capture)
        buttons.addWidget(self.next_button)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.step_heading)
        layout.addWidget(QLabel("Press Space or click Capture to record a sample."))
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.error)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(30)
        self.start_step()

    def start_step(self):
        name, self.folder, count = self.steps[self.step]
        self.targets = {self.policy: count}
        if self.policy == "either":
            self.targets = {"left": count // 2, "right": count - count // 2}
        self.captured = dict.fromkeys(self.targets, 0)
        self.snapshot = None
        self.error.clear()
        self.next_button.setText("Next" if self.step == 0 else "Done")
        self.next_button.setEnabled(False)
        self.capture.setFocus()
        instruction = ("Capture varied examples of this gesture." if self.step == 0 else
                       "Relax your hand, then remake the gesture at a different angle or distance.")
        self.step_heading.setText(f"Step {self.step + 1} of 2: {name} samples. {instruction}")
        self.refresh()

    def advance(self):
        if any(self.captured[side] < limit for side, limit in self.targets.items()):
            return
        if self.step == 0:
            self.step = 1
            self.start_step()
        else:
            self.accept()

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
        self.next_button.setEnabled(expected is None)
        if expected is None:
            self.capture_blocker = f"All samples for this step are saved. Click {self.next_button.text()}."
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
        self.saved[self.step] += 1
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
        self.profile = QComboBox()
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("Name your model")
        self.label = QLineEdit()
        self.label.setPlaceholderText("Example: pinch")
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
        self.generated_count = QSpinBox()
        self.generated_count.setRange(0, 10000)
        self.generated_count.setValue(100)
        self.mirror = QComboBox()
        self.mirror.addItem("Use captured hands", None)
        for side in SIDES:
            self.mirror.addItem(f"Mirror from {side} (experimental)", side)
        for title, widget in (
            ("Training profile", self.profile), ("New model name", self.new_name),
            ("Capture label", self.label), ("Capture hand", self.policy),
            ("Training samples per gesture", self.count), ("Augmentation", self.augmentation),
            ("Generated training samples per gesture", self.generated_count), ("Hand matching", self.mirror),
        ):
            names.addRow(title, widget)

        self.controls = (self.profile, self.new_name, self.label, self.policy,
                         self.count, self.augmentation, self.generated_count, self.mirror,)

        layout = QVBoxLayout(self)
        layout.addLayout(names)
        self.buttons = []
        layout.addWidget(QLabel("Capture at least two different gestures. Each session collects training and holdout samples."))
        for actions in (
            (("Capture samples", self.capture), ("Train model", self.train_model),
             ("Restore previous model", self.restore)),
        ):
            row = QHBoxLayout()
            for label, action in actions:
                button = QPushButton(label)
                button.clicked.connect(action)
                row.addWidget(button)
                self.buttons.append(button)
            layout.addLayout(row)
        self.samples = QTableWidget(0, 4)
        self.samples.setHorizontalHeaderLabels(
            ["Gesture", "Training samples", "Generated training samples", "Holdout samples"],
        )
        self.samples.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.samples.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.samples.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.samples.horizontalHeader().setStretchLastSection(True)
        self.samples.setMinimumHeight(100)
        layout.addWidget(self.samples, 1)
        sample_actions = QHBoxLayout()
        remove_samples = QPushButton("Delete captured samples")
        remove_samples.clicked.connect(self.remove_samples)
        remove_variants = QPushButton("Delete generated samples")
        remove_variants.clicked.connect(self.remove_variants)
        for button in (remove_samples, remove_variants):
            self.buttons.append(button)
            sample_actions.addWidget(button)
        layout.addLayout(sample_actions)

        model_row = QHBoxLayout()
        self.saved_models = QComboBox()
        remove_model = QPushButton("Delete selected model")
        remove_model.clicked.connect(self.remove_model)
        self.buttons.append(remove_model)
        model_row.addWidget(QLabel("Saved custom models"))
        model_row.addWidget(self.saved_models, 1)
        model_row.addWidget(remove_model)
        layout.addLayout(model_row)

        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText("Training time, evaluation scores, and model status appear here.")
        layout.addWidget(self.results, 1)
        self.profile.currentIndexChanged.connect(self.profile_changed)
        self.new_name.editingFinished.connect(self.refresh_samples)
        self.mirror.currentIndexChanged.connect(self.refresh_samples)
        self.augmentation.currentIndexChanged.connect(self.augmentation_changed)
        self.refresh_profiles()
        self.refresh_models()

    def augmentation_changed(self):
        self.generated_count.setEnabled(self.augmentation.currentData() != "none")

    def profile_name(self):
        return self.profile.currentData() or model_identifier(self.new_name.text())

    def refresh_profiles(self, preferred=None):
        selected = preferred or self.profile.currentData()
        names = {path.parent.name for _, path in available_models(self.data_root / "models")}
        names.update(path.name for path in (self.data_root / "samples").glob("*") if path.is_dir())
        self.profile.blockSignals(True)
        self.profile.clear()
        self.profile.addItem("New model", None)
        for name in sorted(names):
            self.profile.addItem(name, name)
        self.profile.setCurrentIndex(max(self.profile.findData(selected), 0))
        self.profile.blockSignals(False)
        self.profile_changed()

    def profile_changed(self):
        self.new_name.setEnabled(self.profile.currentData() is None)
        self.refresh_samples()

    def sample_folders(self):
        profile = self.profile_name()
        primary = self.data_root / "samples" / profile
        return primary, primary / "holdout"

    def refresh_samples(self):
        self.samples.setRowCount(0)
        if self.profile.currentData() is None and not self.new_name.text().strip():
            return
        try:
            training, holdout = map(sample_counts, self.sample_folders())
            path = model_path(self.data_root, self.profile_name(), self.mirror.currentData())
            generated = {}
            if path.is_file():
                model, _ = read_model(path)
                generated = {label: sum(sides.values()) for label, sides in model.generated.items()}
        except (OSError, ValueError, KeyError) as error:
            self.results.setPlainText(str(error))
            return
        labels = sorted(training.keys() | holdout.keys() | generated.keys())
        for row, label in enumerate(labels):
            self.samples.insertRow(row)
            counts = (str(training[label]), str(generated.get(label, 0)), str(holdout[label]))
            for col, text in enumerate((label, *counts)):
                self.samples.setItem(row, col, QTableWidgetItem(text))
        self.samples.resizeColumnsToContents()

    def refresh_models(self):
        previous = self.saved_models.currentData()
        self.saved_models.clear()
        self.saved_models.addItem("Select saved custom model", None)
        for name, path in available_models(self.data_root / "models"):
            self.saved_models.addItem(name, str(path))
        self.saved_models.setCurrentIndex(max(self.saved_models.findData(previous), 0))

    def remove_samples(self):
        row = self.samples.currentRow()
        if row < 0:
            self.results.setPlainText("Select a gesture in the sample table.")
            return
        label = self.samples.item(row, 0).text()
        if not self.confirm_delete("Delete gesture samples?",
                                   f"Delete training and holdout captures for {label!r}? Saved models are kept."):
            return
        try:
            count = delete_gesture_samples(self.sample_folders(), label)
            self.results.setPlainText(f"Deleted {count} captures for {label}.")
        except (OSError, ValueError, KeyError) as error:
            self.results.setPlainText(str(error))
        self.refresh_samples()

    def remove_variants(self):
        row = self.samples.currentRow()
        if row < 0:
            self.results.setPlainText("Select a gesture in the sample table.")
            return
        if self.play_camera_active():
            self.results.setPlainText("Stop the Play camera before changing a model.")
            return
        label = self.samples.item(row, 0).text()
        if not self.confirm_delete("Delete generated samples?",
                                   f"Remove generated samples for {label!r} from this model and its rollback checkpoint?"):
            return
        try:
            path = model_path(self.data_root, self.profile_name(), self.mirror.currentData())
            count = remove_generated(path, label)
            self.results.setPlainText(f"Removed {count} generated samples across saved checkpoints for {label}.")
        except (OSError, ValueError) as error:
            self.results.setPlainText(str(error))
        self.refresh_samples()
        self.models_changed.emit()

    def remove_model(self):
        selected = self.saved_models.currentData()
        if not selected:
            self.results.setPlainText("Select a saved custom model.")
            return
        if self.play_camera_active():
            self.results.setPlainText("Stop the Play camera before deleting a model.")
            return
        if not self.confirm_delete("Delete custom model?", "Delete this custom model and its rollback checkpoint? Captures are kept."):
            return
        try:
            delete_model(self.data_root / "models", Path(selected))
        except (OSError, ValueError) as error:
            self.results.setPlainText(str(error))
        else:
            self.results.setPlainText("Custom model deleted.")
        self.refresh_models()
        self.refresh_profiles()
        self.models_changed.emit()

    def confirm_delete(self, title, message):
        answer = QMessageBox.question(
            self, title, message, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def capture_active(self):
        return self.capture_camera is not None and self.capture_camera.thread.is_alive()

    def busy(self):
        return self.job is not None

    def capture(self):
        if self.play_camera_active() or self.capture_active():
            self.results.setPlainText("Stop the Play camera and wait for it to close before recording.")
            return
        try:
            profile = self.profile_name()
            folders = self.sample_folders()
            label = model_identifier(self.label.text())
            policy = self.policy.currentData()
            if label == NEUTRAL:
                raise ValueError("Neutral recognition is automatic. Enter a custom gesture name.")
            if any(data["label"] == label and data.get("policy") != policy
                   for folder in folders for _, data in sample_records(folder)):
                raise ValueError("Use the saved hand policy for this gesture, or delete its old samples first.")
            count = self.count.value()
            minimum = MIN_SAMPLES * (2 if policy == "either" else 1)
            if count < minimum:
                raise ValueError(f"Select at least {minimum} captures for {policy}.")
        except (OSError, ValueError, KeyError) as error:
            self.results.setPlainText(str(error))
            return
        self.capture_camera = Camera(self.camera_index(), capture_landmarks=True)
        dialog = CaptureDialog(self, self.capture_camera, folders, label, count, policy)
        self.capture_camera.start()
        dialog.exec()
        training, holdout = dialog.saved
        self.results.setPlainText(f"{label}: saved {training} training and {holdout} holdout samples.")
        self.refresh_profiles(profile if training or holdout else None)
        dialog.deleteLater()

    def run_job(self, title, task, refresh_models=False):
        if self.busy():
            return
        self.results.appendPlainText(title)
        for widget in (*self.buttons, *self.controls):
            widget.setEnabled(False)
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
            self.refresh_profiles(self.profile_name())
            self.refresh_models()
            self.models_changed.emit()

    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        for widget in (*self.buttons, *self.controls):
            widget.setEnabled(True)
        self.new_name.setEnabled(self.profile.currentData() is None)
        self.augmentation_changed()

    def train_model(self):
        try:
            name = self.profile_name()
        except ValueError as error:
            self.results.setPlainText(str(error))
            return
        mirror = self.mirror.currentData()
        model = model_path(self.data_root, name, mirror)
        training, holdout = self.sample_folders()
        augmentation = self.augmentation.currentData()
        count = self.generated_count.value() if augmentation != "none" else 0
        task = partial(train, training, model, mirror, augmentation,
                       holdout_folder=holdout, generated_count=count)
        self.run_job("Training and evaluating on CPU...", task, refresh_models=True)

    def restore(self):
        try:
            name = self.profile_name()
            model = model_path(self.data_root, name, self.mirror.currentData())
            restore_model(model)
        except (OSError, ValueError) as error:
            self.results.setPlainText(str(error))
            return
        self.results.setPlainText(f"Restored the previous model for {name}. Restart Play preview to load it.")
        self.refresh_samples()
        self.models_changed.emit()
