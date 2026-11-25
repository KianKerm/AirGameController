"""Capture and preview custom gestures without emitting keyboard input."""

import argparse
from pathlib import Path
import re
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

import cv2
import mediapipe as mp

from airgamecontroller.custom_models import local_data, read_model, restore_model, write_json
from airgamecontroller.pose_classifier import AUGMENTATIONS, HAND_POLICIES, MIN_SAMPLES, NEUTRAL, SIDES, hand_features
from airgamecontroller.training import evaluate, train


MODEL_ASSET = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
WINDOW = "AirGameController - Custom gestures"


def identifier(value):
    value = value.strip().lower().replace(" ", "-")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", value):
        raise argparse.ArgumentTypeError("Use 1-40 letters, digits, hyphens, or underscores.")
    return value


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


def run_camera(index, on_frame, capture=False):
    if not MODEL_ASSET.is_file():
        raise RuntimeError(f"Missing Google Hand Landmarker model at {MODEL_ASSET}")
    latest = None
    lock = Lock()

    def on_result(result, image, timestamp):
        nonlocal latest
        points = usable_hand(result)
        analyzed = cv2.cvtColor(image.numpy_view(), cv2.COLOR_RGB2BGR) if capture else None
        with lock:
            latest = timestamp, analyzed, points

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_ASSET)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result,
    )
    camera = cv2.VideoCapture(index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {index}.")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            timestamp = -1
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError(f"Could not read a frame from camera {index}.")
                timestamp = max(timestamp + 1, monotonic_ns() // 1_000_000)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                landmarker.detect_async(image, timestamp)
                with lock:
                    snapshot = latest
                if snapshot is None or timestamp - snapshot[0] > 350:
                    analyzed, points, analyzed_at = None, None, None
                else:
                    analyzed_at, analyzed, points = snapshot
                preview = cv2.flip(frame if analyzed is None else analyzed, 1)
                caption, on_key = on_frame(analyzed, points, analyzed_at)
                cv2.putText(preview, caption, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(preview, caption, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if on_key is not None and key == ord(" "):
                    on_key()
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def record(index, folder, label, count, policy):
    targets = {policy: count}
    if policy == "either":
        targets = {"left": count // 2, "right": count - count // 2}
    captured = dict.fromkeys(targets, 0)
    last_capture = -1000

    def caption(frame, hand, timestamp):
        pending = [side for side in targets if captured[side] < targets[side]]
        status = f"{label} {sum(captured.values())}/{count}"
        if not pending:
            return f"{status} saved. Q to finish.", None
        expected = pending[0]
        if hand is None or hand[0] != expected:
            return f"{status} | Show only your {expected} hand", None
        side, points = hand
        if timestamp - last_capture < 650:
            return f"{status} | Change angle or distance slightly", None

        def save():
            nonlocal last_capture
            record_sample(folder, label, frame, points, side, policy)
            captured[side] += 1
            last_capture = timestamp

        return f"{status} | {side} {captured[side]}/{targets[side]} | Space to capture", save

    run_camera(index, caption, capture=True)


def preview(index, model_path):
    classifier, _ = read_model(model_path)

    def caption(_frame, hand, _timestamp):
        if hand is None:
            return "Show one fully visible hand", None
        side, points = hand
        label = classifier.predict(points, side) or "Neutral / unknown"
        return f"{side}: {label}", None

    run_camera(index, caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=identifier, default="default")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mirror-from", choices=SIDES,
                        help="Train or preview a separate single-source-hand mirror experiment.")
    parser.add_argument("--data-dir", type=Path, default=local_data())
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("record", help="Record labeled webcam snapshots.")
    capture.add_argument("label", type=identifier, help="Use 'none' for neutral examples.")
    capture.add_argument("--count", type=int, default=10, help="Total captures across the selected hands.")
    capture.add_argument("--hand", choices=HAND_POLICIES, default="either")
    training = commands.add_parser("train", help="Fit and save the native CPU classifier.")
    training.add_argument("--augmentation", choices=AUGMENTATIONS, default="basic")
    validation = commands.add_parser("evaluate", help="Score a model on a separate capture profile.")
    validation.add_argument("--samples-profile", required=True, type=identifier)
    commands.add_parser("restore", help="Restore the previous validated model checkpoint.")
    commands.add_parser("preview", help="Show custom predictions from the webcam.")
    args = parser.parse_args()
    samples = args.data_dir / "samples" / args.profile
    suffix = f"-mirror-{args.mirror_from}" if args.mirror_from else ""
    model = args.data_dir / "models" / args.profile / f"landmark-classifier{suffix}.json"

    try:
        if args.command == "record":
            if args.label == NEUTRAL and args.hand != "either":
                parser.error("Record neutral examples with --hand either.")
            minimum = MIN_SAMPLES * (2 if args.hand == "either" else 1)
            if args.count < minimum:
                parser.error(f"--count must be at least {minimum} for --hand {args.hand}.")
            record(args.camera, samples, args.label, args.count, args.hand)
        elif args.command == "train":
            train(samples, model, args.mirror_from, args.augmentation)
        elif args.command == "evaluate":
            if args.samples_profile == args.profile:
                parser.error("Use a separately recorded profile for evaluation.")
            evaluate(model, args.data_dir / "samples" / args.samples_profile)
        elif args.command == "restore":
            restore_model(model)
            print(f"Restored previous checkpoint to {model}")
        else:
            preview(args.camera, model)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
