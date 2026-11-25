"""Small CPU classifier for static MediaPipe hand poses."""

from dataclasses import dataclass

import numpy as np


NEUTRAL = "none"
MIN_SAMPLES = 3
MAX_DISTANCE = 0.22
MIN_MARGIN = 0.035


def hand_features(points):
    """Remove hand position and scale while preserving pose orientation."""
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite 3D hand landmarks.")
    centered = points - points[0]
    scale = np.linalg.norm(centered[[5, 9, 13, 17]], axis=1).mean()
    if scale < 1e-6:
        raise ValueError("Hand landmarks have insufficient extent.")
    return centered / scale


def pose_variants(pose):
    yield pose
    for degrees in (-8, 8):
        angle = np.deg2rad(degrees)
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        yield pose @ rotation.T


@dataclass
class PoseClassifier:
    examples: dict

    @classmethod
    def fit(cls, samples):
        groups = {}
        for label, points in samples:
            groups.setdefault(label, []).append(hand_features(points))
        if NEUTRAL not in groups or len(groups) < 2:
            raise ValueError("Record neutral ('none') and at least one custom gesture.")
        for label, poses in groups.items():
            if len(poses) < MIN_SAMPLES:
                raise ValueError(f"{label!r} needs at least {MIN_SAMPLES} captures.")
        return cls({
            label: np.array([list(pose_variants(pose)) for pose in poses])
            for label, poses in groups.items()
        })

    def predict(self, points):
        pose = hand_features(points)
        distances = []
        for label, examples in self.examples.items():
            errors = np.sqrt(np.mean((examples - pose) ** 2, axis=(-2, -1)))
            # Each original capture contributes one distance, regardless of augmentation.
            closest = np.sort(errors.min(axis=1))[:MIN_SAMPLES]
            distances.append((float(closest.mean()), label))
        distances.sort()
        (best, label), (second, _) = distances[:2]
        if label == NEUTRAL or best > MAX_DISTANCE or second - best < MIN_MARGIN:
            return None
        return label

    def to_dict(self):
        return {
            "version": 1,
            "examples": {label: poses.tolist() for label, poses in self.examples.items()},
        }

    @classmethod
    def from_dict(cls, model):
        if model.get("version") != 1:
            raise ValueError("Unsupported classifier format.")
        examples = {
            label: np.asarray(poses, dtype=float)
            for label, poses in model["examples"].items()
        }
        if NEUTRAL not in examples or len(examples) < 2:
            raise ValueError("Classifier is missing required classes.")
        for poses in examples.values():
            if poses.ndim != 4 or poses.shape[1:] != (3, 21, 3):
                raise ValueError("Classifier contains malformed landmarks.")
            if len(poses) < MIN_SAMPLES or not np.isfinite(poses).all():
                raise ValueError("Classifier contains invalid examples.")
        return cls(examples)
