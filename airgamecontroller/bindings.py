"""Edit and persist gesture bindings for built-in and custom models."""

import json
import os
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from airgamecontroller.custom_models import available_models, read_model
from airgamecontroller.pose_classifier import NEUTRAL
from airgamecontroller.gesture_keys import GESTURES, KEY_CODES, MOUSE_BUTTONS, Binding, GestureKeys, parse_binding


MOUSE_LABELS = dict(zip(MOUSE_BUTTONS, ("Mouse left", "Mouse right", "Mouse middle", "Mouse X1", "Mouse X2")))


def binding_path():
    data = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return data / "AirGameController" / "profiles" / "desktop-bindings.json"


def load_bindings(path, gestures):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if data["version"] != 1 or not isinstance(data["bindings"], list):
        raise ValueError("Unsupported binding file.")
    allowed = {item.lower() for item in gestures}
    entries = [parse_binding(entry, gestures=None) for entry in data["bindings"]]
    bindings = [item for item in entries if item[0] in allowed]
    GestureKeys(bindings)
    return bindings


class BindingsPage(QWidget):
    changed = Signal()

    def __init__(self, path=None, gestures=GESTURES):
        super().__init__()
        self.path = path if path is not None else binding_path()
        self.bindings = []
        self.gestures = gestures
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Gesture", "Input", "Action", "Minimum confidence"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.gesture = QComboBox()
        for gesture in self.gestures:
            self.gesture.addItem(gesture.replace("_", " "), gesture.lower())
        self.key = QComboBox()
        for key in KEY_CODES:
            self.key.addItem(key, key)
        for button, label in MOUSE_LABELS.items():
            self.key.addItem(label, button)
        self.mode = QComboBox()
        self.mode.addItems(["Hold", "Tap", "Repeat"])
        add = QPushButton("Add binding")
        add.clicked.connect(self.add_binding)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)

        self.minimum_enabled = QCheckBox("Minimum confidence")
        self.minimum = QSpinBox()
        self.minimum.setRange(0, 100)
        self.minimum.setValue(60)
        self.minimum.setSuffix("%")
        self.minimum.setEnabled(False)
        self.minimum_enabled.toggled.connect(self.minimum.setEnabled)
        self.minimum_enabled.setToolTip("Require this score in Play before sending the bound input.")
        apply = QPushButton("Apply to selected binding")
        apply.clicked.connect(self.apply_confidence)
        self.table.itemSelectionChanged.connect(self.load_selected_confidence)
        confidence = QHBoxLayout()
        for widget in (self.minimum_enabled, self.minimum, apply):
            confidence.addWidget(widget)
        confidence.addStretch(1)

        form = QHBoxLayout()
        for widget in (self.gesture, self.key, self.mode, add):
            form.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(confidence)
        layout.addWidget(self.table)
        layout.addWidget(remove)
        layout.addWidget(self.message)
        self.load()

    def load(self):
        try:
            bindings = load_bindings(self.path, self.gestures)
        except (OSError, AttributeError, TypeError, ValueError, KeyError) as error:
            self.message.setText(f"Could not load saved bindings: {error}")
            return
        self.bindings = bindings
        self.refresh()

    def refresh(self):
        self.table.setRowCount(len(self.bindings))
        names = {name.lower(): name.replace("_", " ") for name in self.gestures}
        for row, (gesture, key, mode, confidence) in enumerate(self.bindings):
            minimum = "Automatic" if confidence is None else f"{confidence}%"
            values = (names[gesture], MOUSE_LABELS.get(key, key), mode.title(), minimum)
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    def save(self, bindings):
        try:
            bindings = GestureKeys(bindings).bindings
            self.path.parent.mkdir(parents=True, exist_ok=True)
            entries = []
            for gesture, key, mode, confidence in bindings:
                suffix = "" if confidence is None else f"@{confidence}"
                entries.append(f"{gesture}={key}:{mode}{suffix}")
            data = {"version": 1, "bindings": entries}
            payload = json.dumps(data, indent=2).encode("utf-8")
            output = QSaveFile(str(self.path))
            if not output.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(output.errorString())
            if output.write(payload) != len(payload):
                output.cancelWriting()
                raise OSError(output.errorString())
            if not output.commit():
                raise OSError(output.errorString())
        except (OSError, ValueError) as error:
            self.message.setText(str(error))
            return
        self.bindings = bindings
        self.refresh()
        self.message.setText("Bindings saved.")
        self.changed.emit()

    def add_binding(self):
        if not self.gestures:
            return
        binding = Binding(self.gesture.currentData(), self.key.currentData(),
                          self.mode.currentText().lower(), self.selected_confidence())
        if any(existing[:3] == binding[:3] for existing in self.bindings):
            self.message.setText("That binding already exists. Select it to change its minimum confidence.")
            return
        if any(existing.gesture == binding.gesture and existing.key != binding.key
               for existing in self.bindings):
            answer = QMessageBox.question(
                self, "Multiple inputs for one gesture",
                "This gesture already has an input. It will trigger multiple inputs together. Add this binding?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.save([*self.bindings, binding])

    def selected_confidence(self):
        return self.minimum.value() if self.minimum_enabled.isChecked() else None

    def load_selected_confidence(self):
        rows = self.table.selectionModel().selectedRows()
        if len(rows) != 1 or rows[0].row() >= len(self.bindings):
            return
        confidence = self.bindings[rows[0].row()].confidence
        self.minimum_enabled.setChecked(confidence is not None)
        self.minimum.setValue(60 if confidence is None else confidence)

    def apply_confidence(self):
        rows = self.table.selectionModel().selectedRows()
        if len(rows) != 1:
            self.message.setText("Select one binding to update its minimum confidence.")
            return
        row = rows[0].row()
        bindings = list(self.bindings)
        bindings[row] = bindings[row]._replace(confidence=self.selected_confidence())
        self.save(bindings)

    def remove_selected(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        if rows:
            self.save([binding for row, binding in enumerate(self.bindings) if row not in rows])



class BindingsWorkspace(QWidget):
    changed = Signal()

    def __init__(self, model_root, path=None):
        super().__init__()
        self.model_root = model_root
        self.path = path if path is not None else binding_path()
        self.picker = QComboBox()
        self.editor = None
        self.layout = QVBoxLayout(self)
        form = QHBoxLayout()
        form.addWidget(QLabel("Model profile"))
        form.addWidget(self.picker, 1)
        self.layout.addLayout(form)
        self.picker.currentIndexChanged.connect(self.open_editor)
        self.refresh_models()

    def refresh_models(self):
        selected = self.picker.currentData()
        self.picker.blockSignals(True)
        self.picker.clear()
        self.picker.addItem("Built-in gestures", None)
        for name, path in available_models(self.model_root):
            self.picker.addItem(f"Custom: {name}", str(path))
        self.picker.setCurrentIndex(max(self.picker.findData(selected), 0))
        self.picker.blockSignals(False)
        self.open_editor()

    def open_editor(self):
        if self.editor is not None:
            self.layout.removeWidget(self.editor)
            self.editor.deleteLater()
        model = self.picker.currentData()
        if model:
            try:
                classifier, _ = read_model(Path(model))
            except (OSError, ValueError) as error:
                self.editor = QLabel(f"Could not load this model: {error}")
                self.editor.setWordWrap(True)
                self.layout.addWidget(self.editor, 1)
                return
            self.editor = BindingsPage(self.profile_path(model), self.gestures(classifier))
        else:
            self.editor = BindingsPage(self.path)
        self.editor.changed.connect(self.changed)
        self.layout.addWidget(self.editor, 1)

    def profile_path(self, model):
        model = Path(model)
        return self.path.parent / "custom-bindings" / model.parent.name / model.name

    @staticmethod
    def gestures(classifier):
        return tuple(sorted(classifier.policies.keys() - {NEUTRAL}))

    def for_model(self, model, classifier):
        if model is None:
            return load_bindings(self.path, GESTURES)
        return load_bindings(self.profile_path(model), self.gestures(classifier))
