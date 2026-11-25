"""Manage saved models and profiles separately from capture and training."""

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from airgamecontroller.custom_models import available_models, delete_model, restore_model
from airgamecontroller.user_data import delete_profile, profile_names


def confirm_deletion(parent, title, message):
    answer = QMessageBox.warning(
        parent, title, message, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return answer == QMessageBox.StandardButton.Yes


class ModelsPage(QWidget):
    changed = Signal()

    def __init__(self, root, busy):
        super().__init__()
        self.root = root
        self.busy = busy
        self.profiles = QComboBox()
        self.models = QComboBox()
        form = QFormLayout()
        form.addRow("Saved profile", self.profiles)
        form.addRow("Saved custom model", self.models)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        actions = QHBoxLayout()
        for label, action in (
            ("Restore previous model", self.restore),
            ("Delete model", self.remove_model),
            ("Delete profile", self.remove_profile),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.refresh()

    def refresh(self):
        profile = self.profiles.currentData()
        model = self.models.currentData()
        self.profiles.clear()
        self.profiles.addItem("Select profile", None)
        for name in profile_names(self.root):
            self.profiles.addItem(name, name)
        self.profiles.setCurrentIndex(max(self.profiles.findData(profile), 0))
        self.models.clear()
        self.models.addItem("Select custom model", None)
        for label, path in available_models(self.root / "models"):
            self.models.addItem(label, str(path))
        self.models.setCurrentIndex(max(self.models.findData(model), 0))

    def perform(self, operation, message):
        try:
            operation()
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
        else:
            self.status.setText(message)
        self.refresh()
        self.changed.emit()

    def selected_model(self):
        if self.busy():
            self.status.setText("Stop the camera and wait for training to finish before changing a model.")
            return None
        selected = self.models.currentData()
        if not selected:
            self.status.setText("Select a saved custom model.")
            return None
        return Path(selected)

    def restore(self):
        model = self.selected_model()
        if model is not None:
            self.perform(lambda: restore_model(model), "Previous model restored.")

    def remove_model(self):
        model = self.selected_model()
        if model is not None and confirm_deletion(
            self, "Delete custom model?",
            "Permanently remove this model and its rollback checkpoint? The profile and captures are kept.",
        ):
            self.perform(lambda: delete_model(self.root / "models", model), "Model deleted.")

    def remove_profile(self):
        if self.busy():
            self.status.setText("Stop the camera and wait for training to finish before deleting a profile.")
            return
        profile = self.profiles.currentData()
        if not profile:
            self.status.setText("Select a saved profile.")
            return
        if confirm_deletion(
            self, "Delete profile?",
            f"Permanently remove {profile!r} and all its captures, custom models, checkpoints, and bindings?",
        ):
            self.perform(lambda: delete_profile(self.root, profile), f"Profile {profile!r} deleted.")
