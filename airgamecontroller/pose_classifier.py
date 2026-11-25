"""Small CPU classifier for static MediaPipe hand poses."""

from dataclasses import dataclass

import numpy as np


NEUTRAL = "none"
SIDES = ("left", "right")
HAND_POLICIES = (*SIDES, "either")
MIN_SAMPLES = 3
MAX_DISTANCE = 0.22
MIN_MARGIN = 0.035
AUGMENTATIONS = {"none": 1, "basic": 3, "viewpoint": 7}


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


def pose_variants(pose, augmentation, count, rng):
    yield pose
    planes = ((0, 1),) if augmentation == "basic" else ((0, 1), (1, 2), (0, 2))
    for _ in range(count):
        variant = pose.copy()
        for first, second in planes:
            angle = np.deg2rad(rng.uniform(-8, 8))
            cosine, sine = np.cos(angle), np.sin(angle)
            x, y = variant[:, first].copy(), variant[:, second].copy()
            variant[:, first] = cosine * x - sine * y
            variant[:, second] = sine * x + cosine * y
        yield variant


@dataclass
class PoseClassifier:
    examples: dict
    policies: dict
    mirror_from: str | None
    augmentation: str
    generated: dict

    @classmethod
    def fit(cls, samples, mirror_from=None, augmentation="basic", generated_count=None):
        if augmentation not in AUGMENTATIONS:
            raise ValueError("Unknown landmark augmentation.")
        groups = {}
        policies = {}
        for label, points, side, policy in samples:
            if side not in SIDES or policy not in HAND_POLICIES:
                raise ValueError("Capture is missing a valid hand and policy. Re-record with a new profile.")
            if policies.setdefault(label, policy) != policy:
                raise ValueError(f"All captures for {label!r} must use the same hand policy.")
            if policy != "either" and side != policy:
                raise ValueError(f"{label!r} contains a capture from the wrong hand.")
            groups.setdefault(label, {}).setdefault(side, []).append(hand_features(points))
        if len(groups.keys() - {NEUTRAL}) < 2:
            raise ValueError("Record at least two different custom gestures before training.")
        if NEUTRAL in policies and policies[NEUTRAL] != "either":
            raise ValueError("Neutral captures must use the Either hand policy.")

        examples = {}
        for label, by_side in groups.items():
            policy = policies[label]
            required_sides = SIDES if policy == "either" else (policy,)
            if mirror_from and policy == "either":
                required_sides = (mirror_from,)
            examples[label] = {}
            for side in required_sides:
                poses = by_side.get(side, [])
                if len(poses) < MIN_SAMPLES:
                    raise ValueError(f"{label!r} needs at least {MIN_SAMPLES} {side}-hand captures.")
                examples[label][side] = poses

        if generated_count is not None and (
            generated_count < 0 or (augmentation == "none" and generated_count)
        ):
            raise ValueError("Choose a nonnegative generated count, or zero with no augmentation.")
        generated = {}
        rng = np.random.default_rng(42)
        for label, sides in examples.items():
            originals = sum(len(poses) for poses in sides.values())
            if generated_count is None:
                count_for_label = originals * (AUGMENTATIONS[augmentation] - 1)
            else:
                count_for_label = generated_count if label != NEUTRAL else 0
            per_capture, extra = divmod(count_for_label, originals)
            generated[label] = {}
            for side, poses in sides.items():
                # Pad uneven groups with their original pose, which adds no new match.
                additional = min(extra, len(poses))
                rows = []
                for index, pose in enumerate(poses):
                    count = per_capture + (index < additional)
                    variants = list(pose_variants(pose, augmentation, count, rng))
                    if additional and index >= additional:
                        variants.append(pose)
                    rows.append(variants)
                sides[side] = np.asarray(rows)
                generated[label][side] = per_capture * len(poses) + additional
                extra -= additional
        return cls(examples, policies, mirror_from, augmentation, generated)

    def predict(self, points, side):
        return self.predict_match(points, side)[0]

    def predict_match(self, points, side):
        if side not in SIDES:
            return None, 0.0
        pose = hand_features(points)
        distances = []
        for label, by_side in self.examples.items():
            if self.policies[label] not in ("either", side):
                continue
            source = self.mirror_from if self.policies[label] == "either" else None
            examples = by_side.get(source or side, by_side.get("legacy"))
            if examples is None:
                continue
            # Reflect only lateral position, using the unmirrored camera's handedness.
            query = pose * [-1, 1, 1] if source and source != side else pose
            errors = np.sqrt(np.mean((examples - query) ** 2, axis=(-2, -1)))
            closest = np.sort(errors.min(axis=1))[:MIN_SAMPLES]
            distances.append((float(closest.mean()), label))
        if not distances:
            return None, 0.0
        distances.sort()
        best, label = distances[0]
        ambiguous = len(distances) > 1 and distances[1][0] - best < MIN_MARGIN
        if label == NEUTRAL or best > MAX_DISTANCE or ambiguous:
            return None, 0.0
        return label, max(0.0, 1.0 - best / MAX_DISTANCE)

    def to_dict(self):
        return {
            "version": 4,
            "generated": self.generated,
            "augmentation": self.augmentation,
            "policies": self.policies,
            "mirror_from": self.mirror_from,
            "examples": {
                label: {side: poses.tolist() for side, poses in by_side.items()}
                for label, by_side in self.examples.items()
            },
        }

    @classmethod
    def from_dict(cls, model):
        version = model.get("version")
        raw_examples = model["examples"]
        augmentation = model.get("augmentation") if version in (3, 4) else "basic"
        if augmentation not in AUGMENTATIONS:
            raise ValueError("Unsupported landmark augmentation.")
        if version == 1:
            raw_examples = {label: {"legacy": poses} for label, poses in raw_examples.items()}
            policies = dict.fromkeys(raw_examples, "either")
            mirror_from = None
        elif version in (2, 3, 4):
            policies = model["policies"]
            mirror_from = model["mirror_from"]
        else:
            raise ValueError("Unsupported classifier format.")
        if (len(raw_examples) < 2
                or policies.keys() != raw_examples.keys()
                or any(policy not in HAND_POLICIES for policy in policies.values())
                or mirror_from not in (*SIDES, None)):
            raise ValueError("Classifier contains invalid hand policies.")
        examples = {}
        generated = {}
        raw_generated = model["generated"] if version == 4 else None
        if raw_generated is not None and raw_generated.keys() != raw_examples.keys():
            raise ValueError("Classifier has inconsistent generated counts.")
        for label, by_side in raw_examples.items():
            policy = policies[label]
            if policy == "either":
                expected = {mirror_from} if mirror_from else set(SIDES)
            else:
                expected = {policy}
            if set(by_side) != expected and not (
                mirror_from is None and policy == "either" and set(by_side) == {"legacy"}
            ):
                raise ValueError("Classifier contains inconsistent hand data.")
            examples[label] = {}
            generated[label] = {}
            if raw_generated is not None and raw_generated[label].keys() != by_side.keys():
                raise ValueError("Classifier has inconsistent generated hand counts.")
            for side, values in by_side.items():
                poses = np.asarray(values, dtype=float)
                if (poses.ndim != 4 or poses.shape[1] < 1 or poses.shape[2:] != (21, 3)
                        or (version < 4 and poses.shape[1] != AUGMENTATIONS[augmentation])):
                    raise ValueError("Classifier contains malformed landmarks.")
                maximum = len(poses) * (poses.shape[1] - 1)
                count = raw_generated[label][side] if raw_generated is not None else maximum
                if type(count) is not int or not 0 <= count <= maximum or (augmentation == "none" and count):
                    raise ValueError("Classifier contains malformed landmarks.")
                if len(poses) < MIN_SAMPLES or not np.isfinite(poses).all():
                    raise ValueError("Classifier contains invalid examples.")
                examples[label][side] = poses
                generated[label][side] = count
        return cls(examples, policies, mirror_from, augmentation, generated)
