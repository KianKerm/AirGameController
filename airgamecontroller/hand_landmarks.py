"""Shared MediaPipe landmark capture and hand-quality checks."""

from pathlib import Path

import mediapipe as mp

from airgamecontroller.pose_classifier import SIDES, hand_features


LANDMARK_ASSET = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def create_landmarker(callback):
    if not LANDMARK_ASSET.is_file():
        raise RuntimeError(f"Missing Google Hand Landmarker model at {LANDMARK_ASSET}")
    vision = mp.tasks.vision
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_ASSET)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            result_callback=callback,
        )
    )


def usable_hand(result):
    if len(result.hand_landmarks) != 1 or len(result.hand_world_landmarks) != 1:
        return None
    if any(not (0.01 <= point.x <= 0.99 and 0.01 <= point.y <= 0.99)
           for point in result.hand_landmarks[0]):
        return None
    points = [(point.x, point.y, point.z) for point in result.hand_world_landmarks[0]]
    try:
        hand_features(points)
    except ValueError:
        return None
    if len(result.handedness) != 1 or not result.handedness[0]:
        return None
    side = result.handedness[0][0].category_name.lower()
    return (side, points) if side in SIDES else None
