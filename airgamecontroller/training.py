"""Train and score custom gestures from separate capture sessions."""

from collections import Counter
from hashlib import sha256
import json
from time import perf_counter
from uuid import uuid4

import cv2

from airgamecontroller.custom_models import activate_model, read_model, write_json
from airgamecontroller.pose_classifier import NEUTRAL, SIDES, PoseClassifier


def record_sample(folder, label, frame, points, side, policy):
    folder.mkdir(parents=True, exist_ok=True)
    sample = folder / uuid4().hex
    image = sample.with_suffix(".jpg")
    encoded, jpg = cv2.imencode(".jpg", frame)
    if not encoded:
        raise RuntimeError("Could not encode the captured image.")
    try:
        image.write_bytes(jpg.tobytes())
        write_json(sample.with_suffix(".json"), {"label": label, "points": points, "side": side, "policy": policy})
    except (OSError, ValueError):
        image.unlink(missing_ok=True)
        raise


def sample_records(folder):
    for path in sorted(folder.glob("*.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))


def sample_counts(folder):
    return Counter(data["label"] for _, data in sample_records(folder))


def delete_gesture_samples(folders, label):
    paths = [path for folder in folders for path, data in sample_records(folder)
             if data["label"] == label]
    for path in paths:
        path.with_suffix(".jpg").unlink(missing_ok=True)
        path.unlink()
    return len(paths)


def load_samples(folder):
    samples = []
    for _, data in sample_records(folder):
        samples.append((data["label"], data["points"], data.get("side"), data.get("policy")))
    if not samples:
        raise ValueError(f"No captures found in {folder}.")
    return samples


def fingerprint(sample):
    _, points, side, _ = sample
    return sha256(json.dumps((side, points), separators=(",", ":")).encode()).hexdigest()


def train(samples_folder, model_path, mirror_from=None, augmentation="basic", *, holdout_folder=None, generated_count=None):
    start = perf_counter()
    samples = load_samples(samples_folder)
    read_finished = perf_counter()
    classifier = PoseClassifier.fit(samples, mirror_from, augmentation, generated_count)
    trained = perf_counter()
    payload = classifier.to_dict()
    hashes_by_label = {}
    for sample in samples:
        hashes_by_label.setdefault(sample[0], set()).add(fingerprint(sample))
    payload["capture_hashes_by_label"] = {label: sorted(hashes) for label, hashes in hashes_by_label.items()}
    payload["capture_hashes"] = sorted({item for group in hashes_by_label.values() for item in group})
    evaluation = ""
    if holdout_folder is not None:
        evaluation = score(classifier, payload, load_samples(holdout_folder), require_coverage=True)
    evaluated = perf_counter()
    activate_model(model_path, payload)
    finished = perf_counter()
    groups = [group for sides in classifier.examples.values() for group in sides.values()]
    originals = sum(group.shape[0] for group in groups)
    variants = sum(sum(by_side.values()) for by_side in classifier.generated.values())
    return (
        f"Saved {len(groups)} label/hand groups using {originals}/{len(samples)} captures and "
        f"{variants} generated variants ({augmentation}) to {model_path}\n"
        f"CPU timings: read {read_finished - start:.3f}s, fit {trained - read_finished:.3f}s, "
        f"evaluate {evaluated - trained:.3f}s, save {finished - evaluated:.3f}s, "
        f"total {finished - start:.3f}s"
        + (f"\n\n{evaluation}" if evaluation else "")
    )


def evaluate(model_path, samples_folder):
    classifier, payload = read_model(model_path)
    return score(classifier, payload, load_samples(samples_folder))


def score(classifier, payload, samples, *, require_coverage=False):
    known = set(payload.get("capture_hashes", []))
    if not known:
        raise ValueError("Retrain this model to record its capture fingerprints before evaluation.")
    if any(fingerprint(sample) in known for sample in samples):
        raise ValueError("Evaluation includes training captures. Record a separate session.")
    counts = Counter()
    for label, points, side, _ in samples:
        if (label != NEUTRAL and label not in classifier.policies) or side not in SIDES:
            raise ValueError(f"Unexpected evaluation label or hand: {label!r}, {side!r}.")
        if classifier.policies.get(label, "either") not in (side, "either"):
            raise ValueError(f"{label!r} uses the {classifier.policies[label]} hand in this model.")
        prediction = classifier.predict(points, side) or NEUTRAL
        counts[label, side, prediction] += 1

    lines = [f"Evaluation: {len(samples)} held-out captures ({classifier.augmentation} augmentation)"]
    for (label, side, prediction), count in sorted(counts.items()):
        lines.append(f"  {side}: {label} -> {prediction}: {count}")
    correct = sum(count for (label, _, prediction), count in counts.items() if label == prediction)
    neutral = sum(count for (label, _, _), count in counts.items() if label == NEUTRAL)
    false_triggers = sum(count for (label, _, prediction), count in counts.items()
                         if label == NEUTRAL and prediction != NEUTRAL)
    neutral_report = f"{false_triggers}/{neutral}" if neutral else "not tested"
    lines.append(f"Correct: {correct}/{len(samples)} | Neutral false triggers: {neutral_report}")
    seen = {(label, side) for label, side, _ in counts}
    missing = [f"{label}/{side}" for label, policy in classifier.policies.items()
               for side in SIDES if label != NEUTRAL and policy in ("either", side) and (label, side) not in seen]
    if require_coverage and missing:
        raise ValueError(f"Record holdout captures for: {', '.join(missing)}.")
    if missing:
        lines.append(f"Missing test coverage: {', '.join(missing)}")
    return "\n".join(lines)
