"""Persistent custom gesture checkpoints shared by the CLI and desktop."""

import json
import os
from pathlib import Path
import re
from uuid import uuid4

from airgamecontroller.pose_classifier import PoseClassifier


MODEL_LABELS = {
    "landmark-classifier.json": "",
    "landmark-classifier-mirror-left.json": " (mirror from left)",
    "landmark-classifier-mirror-right.json": " (mirror from right)",
}


def local_data():
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "AirGameController"


def model_identifier(value):
    value = value.strip().lower().replace(" ", "-")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", value):
        raise ValueError("Use 1-40 letters, digits, hyphens, or underscores.")
    if value in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                 *(f"lpt{i}" for i in range(1, 10))}:
        raise ValueError("Choose a name that Windows permits for a file or folder.")
    return value


def model_path(root, profile, mirror_from=None):
    suffix = f"-mirror-{mirror_from}" if mirror_from else ""
    return root / "models" / profile / f"landmark-classifier{suffix}.json"


def available_models(root):
    for path in sorted(root.glob("*/landmark-classifier*.json")):
        if path.name in MODEL_LABELS and path.is_file():
            yield path.parent.name + MODEL_LABELS[path.name], path


def delete_model(root, path):
    if path.name not in MODEL_LABELS or path.parent.resolve().parent != root.resolve():
        raise ValueError("Select a saved custom model.")
    previous_model(path).unlink(missing_ok=True)
    path.unlink()


def remove_generated(path, label=None):
    removed = 0
    for checkpoint in (path, previous_model(path)):
        try:
            model, payload = read_model(checkpoint)
        except FileNotFoundError:
            continue
        changed = False
        for name, sides in model.examples.items():
            if label is not None and label != name:
                continue
            count = sum(model.generated[name].values())
            if count:
                removed += count
                changed = True
                for side, poses in sides.items():
                    sides[side] = poses[:, :1]
                    model.generated[name][side] = 0
        if changed:
            payload.update(model.to_dict())
            write_json(checkpoint, payload)
    return removed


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
