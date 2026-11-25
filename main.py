import argparse
from pathlib import Path
from threading import Lock
from time import monotonic_ns

import cv2
import mediapipe as mp

from gesture_keys import GestureKeys, parse_binding


WINDOW = "AirGameController - Gesture Recognizer"
DEFAULT_MODEL = Path(__file__).with_name("gesture_recognizer.task")


def draw_gestures(frame, result):
    labels = []
    if result is None:
        labels.append("Waiting for recognition...")
    else:
        for hand, categories in zip(result.handedness, result.gestures):
            side = hand[0].category_name if hand else "Hand"
            gesture = categories[0] if categories else None
            if gesture and gesture.category_name not in ("", "None"):
                name = gesture.category_name.replace("_", " ")
                labels.append(f"{side}: {name} ({gesture.score:.0%})")
            else:
                labels.append(f"{side}: No recognized gesture")
        if not labels:
            labels.append("No hands detected")

    for row, label in enumerate(labels):
        position = (12, 28 + 28 * row)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)


def run_camera(camera_index, model_path, gesture_keys):
    quit_keys = (27,) if any(binding.key == "Q" for binding in gesture_keys.bindings) else (27, ord("q"))
    latest_result = None
    result_lock = Lock()

    def on_result(result, _output_image, timestamp_ms):
        nonlocal latest_result
        with result_lock:
            latest_result = (timestamp_ms, result)

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result,
    )

    camera = cv2.VideoCapture(camera_index)
    window_open = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}. Try --camera 1 for another device.")

        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            timestamp_ms = -1
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError(f"Could not read a frame from camera {camera_index}.")

                timestamp_ms = max(timestamp_ms + 1, monotonic_ns() // 1_000_000)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                recognizer.recognize_async(image, timestamp_ms)

                with result_lock:
                    snapshot = latest_result
                result = None
                if snapshot is not None and timestamp_ms - snapshot[0] <= 500:
                    result = snapshot[1]

                gesture_keys.update(result, timestamp_ms)
                preview = cv2.flip(frame, 1)
                draw_gestures(preview, result)
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in quit_keys or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Recognize hand gestures from a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to a gesture recognizer .task model.")
    parser.add_argument("--bind", action="append", default=[], metavar="GESTURE=KEY[:MODE]",
                        help="Bind a gesture to a key in hold, tap, or repeat mode (default: repeat).")
    args = parser.parse_args()
    try:
        gesture_keys = GestureKeys([parse_binding(binding) for binding in args.bind])
    except ValueError as error:
        parser.error(str(error))
    if not args.model.is_file():
        parser.exit(1, f"Gesture model not found at {args.model}. Download gesture_recognizer.task or pass --model.\n")

    try:
        try:
            run_camera(args.camera, args.model, gesture_keys)
        finally:
            gesture_keys.release(gesture_keys.held)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
