"""Edit and persist the desktop app's built-in gesture bindings."""

import json
import os
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gesture_keys import GESTURES, KEY_CODES, MOUSE_BUTTONS, GestureKeys, parse_binding


MOUSE_LABELS = dict(zip(MOUSE_BUTTONS, ("Mouse left", "Mouse right", "Mouse middle", "Mouse X1", "Mouse X2")))


def binding_path():
    data = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return data / "AirGameController" / "profiles" / "desktop-bindings.json"


class BindingsPage(QWidget):
    changed = Signal()

    def __init__(self, path=None):
        super().__init__()
        self.path = path if path is not None else binding_path()
        self.bindings = []
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Gesture", "Input", "Action"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.gesture = QComboBox()
        for gesture in GESTURES:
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

        form = QHBoxLayout()
        for widget in (self.gesture, self.key, self.mode, add):
            form.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.table)
        layout.addWidget(remove)
        layout.addWidget(self.message)
        self.load()

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1 or not isinstance(data["bindings"], list):
                raise ValueError("Unsupported binding file.")
            bindings = [parse_binding(item) for item in data["bindings"] if isinstance(item, str)]
            if len(bindings) != len(data["bindings"]):
                raise ValueError("Invalid binding entry.")
            GestureKeys(bindings)
        except FileNotFoundError:
            return
        except (OSError, AttributeError, TypeError, ValueError, KeyError) as error:
            self.message.setText(f"Could not load saved bindings: {error}")
            return
        self.bindings = bindings
        self.refresh()

    def refresh(self):
        self.table.setRowCount(len(self.bindings))
        names = {name.lower(): name.replace("_", " ") for name in GESTURES}
        for row, (gesture, key, mode) in enumerate(self.bindings):
            for column, value in enumerate((names[gesture], MOUSE_LABELS.get(key, key), mode.title())):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    def save(self, bindings):
        try:
            GestureKeys(bindings)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {"version": 1, "bindings": [f"{g}={k}:{m}" for g, k, m in bindings]}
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
        binding = (self.gesture.currentData(), self.key.currentData(), self.mode.currentText().lower())
        if binding in self.bindings:
            self.message.setText("That binding already exists.")
            return
        gesture, new_input, _ = binding
        if any(existing == gesture and bound_input != new_input
               for existing, bound_input, _ in self.bindings):
            answer = QMessageBox.question(
                self, "Multiple inputs for one gesture",
                "This gesture already has an input. It will trigger multiple inputs together. Add this binding?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.save([*self.bindings, binding])

    def remove_selected(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        if rows:
            self.save([binding for row, binding in enumerate(self.bindings) if row not in rows])
