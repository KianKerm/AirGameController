"""OpenCV capture and MediaPipe inference, independent of the Qt event loop."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

from airgamecontroller.hand_landmarks import create_landmarker, usable_hand, usable_hands
from airgamecontroller.gesture_keys import strongest_scores


MODEL_ASSET = Path(__file__).resolve().parents[1] / "gesture_recognizer.task"
RESULT_TIMEOUT_MS = 350


def now_ms():
    return monotonic_ns() // 1_000_000


def create_recognizer(callback):
    vision = mp.tasks.vision
    return vision.GestureRecognizer.create_from_options(
        vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_ASSET)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            result_callback=callback,
        )
    )


@dataclass(frozen=True)
class HandMatch:
    side: str
    label: str | None
    confidence: float


@dataclass(frozen=True)
class CustomPrediction:
    hands: tuple[HandMatch, ...]

    def scores(self):
        return strongest_scores((hand.label, hand.confidence) for hand in self.hands)


def custom_prediction(result, classifier):
    return CustomPrediction(tuple(
        HandMatch(side, *classifier.predict_match(points, side))
        for side, points in usable_hands(result)
    ))


def smoke_recognition():
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=np.zeros((240, 320, 3), dtype=np.uint8))
    for factory, submit in ((create_recognizer, "recognize_async"), (create_landmarker, "detect_async")):
        received = Event()
        with factory(lambda *_: received.set()) as task:
            getattr(task, submit)(image, 1)
            if not received.wait(8):
                raise RuntimeError(f"MediaPipe {submit} live-stream callback timed out.")


class Camera:
    def __init__(self, index, capture_factory=cv2.VideoCapture, classifier=None, *, capture_landmarks=False):
        self.index = index
        self.classifier = classifier
        self.capture_landmarks = capture_landmarks
        self.capture_factory = capture_factory
        self.stop_requested = Event()
        self.lock = Lock()
        self.latest = None
        self.status = f"Opening camera {index}..."
        self.thread = Thread(target=self.run, daemon=True, name="camera-capture")

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_requested.set()

    def snapshot(self):
        with self.lock:
            return self.latest, self.status

    def on_result(self, result, image, timestamp):
        if self.stop_requested.is_set():
            return
        if self.classifier is not None:
            result = custom_prediction(result, self.classifier)
        elif self.capture_landmarks:
            result = usable_hand(result)
        with self.lock:
            self.latest = timestamp, image.numpy_view().copy(), result
            self.status = "Camera active"

    def run(self):
        camera = None
        status = "Camera stopped"
        try:
            camera = self.capture_factory(self.index)
            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {self.index}. Check its connection and permissions.")
            uses_landmarks = self.classifier is not None or self.capture_landmarks
            factory = create_landmarker if uses_landmarks else create_recognizer
            with factory(self.on_result) as task:
                submit = task.detect_async if uses_landmarks else task.recognize_async
                timestamp = -1
                while not self.stop_requested.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError(f"Camera {self.index} stopped returning frames.")
                    timestamp = max(timestamp + 1, now_ms())
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    submit(image, timestamp)
        except (RuntimeError, OSError, ValueError, cv2.error) as error:
            status = str(error)
        finally:
            with self.lock:
                self.latest = None
                self.status = "Camera stopped" if self.stop_requested.is_set() else status
            if camera is not None:
                camera.release()
