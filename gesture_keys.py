import ctypes
from ctypes import wintypes
from typing import NamedTuple


GESTURES = (
    "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down",
    "Thumb_Up", "Victory", "ILoveYou",
)
KEY_CODES = {key: ord(key) for key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
KEY_CODES.update(SPACE=0x20, LEFT=0x25, UP=0x26, RIGHT=0x27, DOWN=0x28)

MOUSE_BUTTONS = {
    "MOUSE_LEFT": (0x0002, 0x0004, 0),
    "MOUSE_RIGHT": (0x0008, 0x0010, 0),
    "MOUSE_MIDDLE": (0x0020, 0x0040, 0),
    "MOUSE_X1": (0x0080, 0x0100, 1),
    "MOUSE_X2": (0x0080, 0x0100, 2),
}

ULONG_PTR = ctypes.c_size_t


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD),
    ]


class InputData(ctypes.Union):
    _fields_ = [("mi", MouseInput), ("ki", KeyboardInput), ("hi", HardwareInput)]


class Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("data", InputData)]


def send_key(key, pressed):
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    send_input = user32.SendInput
    send_input.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
    send_input.restype = wintypes.UINT
    if key in MOUSE_BUTTONS:
        down, up, button = MOUSE_BUTTONS[key]
        event = Input(0, InputData(mi=MouseInput(0, 0, button, down if pressed else up, 0, 0)))
    else:
        event = keyboard_event(user32, key, pressed)
    if send_input(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
        action = "press" if pressed else "release"
        raise RuntimeError(f"Windows could not {action} {key}.")


def keyboard_event(user32, key, pressed):
    scan_code = user32.MapVirtualKeyW(KEY_CODES[key], 4)
    if not scan_code:
        raise RuntimeError(f"Windows could not map key {key} to a scan code.")

    flags = 0x08  # KEYEVENTF_SCANCODE
    if scan_code >> 8 == 0xE0:
        flags |= 0x01  # KEYEVENTF_EXTENDEDKEY
    if not pressed:
        flags |= 0x02  # KEYEVENTF_KEYUP
    return Input(1, InputData(ki=KeyboardInput(0, scan_code & 0xFF, flags, 0, 0)))


class Binding(NamedTuple):
    gesture: str
    key: str
    mode: str
    confidence: int | None = None


def parse_binding(value, gestures=GESTURES):
    if not isinstance(value, str):
        raise ValueError("Invalid binding entry.")
    value, threshold_separator, threshold = value.partition("@")
    confidence = None
    if threshold_separator:
        threshold = threshold.strip()
        if not threshold.isascii() or not threshold.isdecimal() or not 0 <= int(threshold) <= 100:
            raise ValueError("Minimum confidence must be a whole percentage from 0 to 100.")
        confidence = int(threshold)
    gesture, _, action = value.partition("=")
    key, separator, mode = action.partition(":")
    mode = mode.strip().lower() if separator else "repeat"
    gesture = gesture.strip().lower()
    key = key.strip().upper()
    if (not gesture or (gestures is not None and gesture not in {name.lower() for name in gestures})
            or (key not in KEY_CODES and key not in MOUSE_BUTTONS)):
        raise ValueError(
            f"Invalid binding {value!r}. Use GESTURE=KEY with a supported key or mouse button. "
            f"Gestures: {', '.join(GESTURES)}."
        )
    if mode not in ("hold", "tap", "repeat"):
        raise ValueError(f"Invalid mode {mode!r}. Choose hold, tap, or repeat.")
    return Binding(gesture, key, mode, confidence)


def strongest_scores(matches):
    scores = {}
    for name, score in matches:
        if name and name.lower() != "none":
            label = name.lower()
            scores[label] = max(scores.get(label, 0.0), score)
    return scores


def gesture_scores(result):
    if result is None:
        return {}
    return strongest_scores(
        (categories[0].category_name, categories[0].score)
        for categories in result.gestures if categories
    )


KEY_DOWN_MS = 40
KEY_UP_MS = 80


class GestureKeys:
    def __init__(self, bindings, emit=send_key):
        self.bindings = [Binding(*binding) for binding in bindings]
        self.modes = {}
        for binding in self.bindings:
            if self.modes.setdefault(binding.key, binding.mode) != binding.mode:
                raise ValueError(f"All bindings for {binding.key} must use the same mode.")
        self.emit = emit
        self.active = set()
        self.held = set()
        self.next_transition = {}

    def update(self, result, timestamp_ms, *, allow_mouse=True):
        self.update_scores(gesture_scores(result), timestamp_ms, allow_mouse=allow_mouse)

    def update_scores(self, scores, timestamp_ms, *, allow_mouse=True):
        desired = {
            key for gesture, key, _, confidence in self.bindings
            if gesture in scores and (allow_mouse or key not in MOUSE_BUTTONS)
            and (confidence is None or scores[gesture] >= confidence / 100)
        }
        newly_active = desired - self.active
        self.active = desired

        for key, mode in self.modes.items():
            if key in MOUSE_BUTTONS and not allow_mouse:
                self.release(self.held & {key})
                self.next_transition.pop(key, None)
            elif mode == "tap":
                if key in self.held and timestamp_ms >= self.next_transition[key]:
                    self.release({key})
                if key in newly_active and key not in self.held:
                    self.press(key)
                    self.next_transition[key] = timestamp_ms + KEY_DOWN_MS
            elif key not in desired:
                self.release(self.held & {key})
                self.next_transition.pop(key, None)
            elif mode == "hold":
                if key not in self.held:
                    self.press(key)
            elif timestamp_ms >= self.next_transition.get(key, timestamp_ms):
                if key in self.held:
                    self.release({key})
                    self.next_transition[key] = timestamp_ms + KEY_UP_MS
                else:
                    self.press(key)
                    self.next_transition[key] = timestamp_ms + KEY_DOWN_MS

    def press(self, key):
        self.emit(key, True)
        self.held.add(key)


    def release(self, keys):
        first_error = None
        for key in sorted(keys):
            try:
                self.emit(key, False)
            except RuntimeError as error:
                if first_error is None:
                    first_error = error
            else:
                self.held.remove(key)
        if first_error is not None:
            raise first_error
