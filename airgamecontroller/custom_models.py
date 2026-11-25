"""Persistent custom gesture checkpoints shared by the CLI and desktop."""

import json
import os
from pathlib import Path
from uuid import uuid4

from airgamecontroller.pose_classifier import PoseClassifier


def local_data():
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "AirGameController"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_model(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        model = PoseClassifier.from_dict(payload)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid gesture model {path.name}: {error}") from error
    return model, payload


def previous_model(path):
    return path.with_name(f"{path.stem}.previous.json")


def activate_model(path, payload):
    PoseClassifier.from_dict(payload)
    try:
        _, current = read_model(path)
    except (FileNotFoundError, ValueError):
        pass
    else:
        write_json(previous_model(path), current)
    write_json(path, payload)


def restore_model(path):
    _, previous = read_model(previous_model(path))
    write_json(path, previous)
