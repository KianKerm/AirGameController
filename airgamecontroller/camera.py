"""OpenCV capture and MediaPipe inference, independent of the Qt event loop."""

from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np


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


def smoke_recognition():
    received = Event()
    with create_recognizer(lambda *_: received.set()) as recognizer:
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=np.zeros((240, 320, 3), dtype=np.uint8))
        recognizer.recognize_async(image, 1)
        if not received.wait(8):
            raise RuntimeError("MediaPipe live-stream callback timed out.")


class Camera:
    def __init__(self, index, capture_factory=cv2.VideoCapture):
        self.index = index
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
            with create_recognizer(self.on_result) as recognizer:
                timestamp = -1
                while not self.stop_requested.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError(f"Camera {self.index} stopped returning frames.")
                    timestamp = max(timestamp + 1, now_ms())
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    recognizer.recognize_async(image, timestamp)
        except (RuntimeError, OSError, ValueError, cv2.error) as error:
            status = str(error)
        finally:
            with self.lock:
                self.latest = None
                self.status = "Camera stopped" if self.stop_requested.is_set() else status
            if camera is not None:
                camera.release()
