"""Remove user-owned capture, model, and binding data within the app-data root."""

import json
from pathlib import Path
from shutil import rmtree

from airgamecontroller.custom_models import MODEL_LABELS, model_identifier, previous_model, read_model, write_json
from airgamecontroller.pose_classifier import NEUTRAL
from airgamecontroller.training import delete_gesture_samples


PROFILE_DIRECTORIES = (Path("samples"), Path("models"), Path("profiles/custom-bindings"))


def profile_names(root):
    names = set()
    for directory in PROFILE_DIRECTORIES:
        for path in (root / directory).glob("*"):
            if path.is_dir():
                names.add(path.name)
    return sorted(names)


def checked_path(root, relative):
    target = root / relative
    if target.resolve() != root.resolve() / relative:
        raise ValueError(f"Cannot change data through a linked directory: {target}")
    return target


def delete_profile(root, name):
    if model_identifier(name) != name:
        raise ValueError("Select a saved profile.")
    paths = [checked_path(root, directory / name) for directory in PROFILE_DIRECTORIES]
    for path in paths:
        if path.exists() and not path.is_dir():
            raise ValueError(f"Expected a directory at {path}.")
    for path in paths:
        if path.is_dir():
            rmtree(path)


def delete_all_data(root):
    resolved = root.resolve()
    if (root.name.casefold() != "airgamecontroller" or resolved != root.absolute()
            or Path(__file__).resolve().is_relative_to(resolved)):
        raise ValueError("The app data directory could not be verified.")
    if root.exists():
        rmtree(root)


def model_changes(directory, label):
    for name in MODEL_LABELS:
        current = directory / name
        for path in (current, previous_model(current)):
            if not path.is_file():
                continue
            model, payload = read_model(path)
            if label not in model.policies:
                continue
            model.examples.pop(label)
            model.policies.pop(label)
            model.generated.pop(label)
            if len(model.policies.keys() - {NEUTRAL}) < 2:
                yield path, None
                continue
            hashes = payload.get("capture_hashes_by_label", {})
            hashes.pop(label, None)
            payload["capture_hashes"] = sorted({item for group in hashes.values() for item in group})
            payload.update(model.to_dict())
            yield path, payload


def binding_changes(directory, label):
    for name in MODEL_LABELS:
        path = directory / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            kept = [entry for entry in data["bindings"] if entry.partition("=")[0].lower() != label]
            if kept != data["bindings"]:
                data["bindings"] = kept
                yield path, data


def delete_gesture(root, profile, label):
    if model_identifier(profile) != profile or model_identifier(label) != label:
        raise ValueError("Select a saved gesture.")
    samples = checked_path(root, Path("samples") / profile)
    holdout = checked_path(root, Path("samples") / profile / "holdout")
    models = checked_path(root, Path("models") / profile)
    bindings = checked_path(root, Path("profiles/custom-bindings") / profile)
    changes = [*model_changes(models, label), *binding_changes(bindings, label)]
    count = delete_gesture_samples((samples, holdout), label)
    removed_models = 0
    for path, data in changes:
        if data is None:
            path.unlink()
            removed_models += 1
        else:
            write_json(path, data)
    return count, removed_models
