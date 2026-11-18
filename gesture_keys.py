import ctypes
from ctypes import wintypes


GESTURES = (
    "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down",
    "Thumb_Up", "Victory", "ILoveYou",
)
KEY_CODES = {key: ord(key) for key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
KEY_CODES.update(SPACE=0x20, LEFT=0x25, UP=0x26, RIGHT=0x27, DOWN=0x28)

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
    scan_code = user32.MapVirtualKeyW(KEY_CODES[key], 4)
    if not scan_code:
        raise RuntimeError(f"Windows could not map key {key} to a scan code.")

    flags = 0x08  # KEYEVENTF_SCANCODE
    if scan_code >> 8 == 0xE0:
        flags |= 0x01  # KEYEVENTF_EXTENDEDKEY
    if not pressed:
        flags |= 0x02  # KEYEVENTF_KEYUP
    event = Input(1, InputData(ki=KeyboardInput(0, scan_code & 0xFF, flags, 0, 0)))
    if send_input(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
        raise RuntimeError(f"Windows could not send {'key-down' if pressed else 'key-up'} for {key}.")


def parse_binding(value):
    gesture, _, key = value.partition("=")
    gesture = gesture.strip().lower()
    key = key.strip().upper()
    if gesture not in {name.lower() for name in GESTURES} or key not in KEY_CODES:
        raise ValueError(
            f"Invalid binding {value!r}. Use GESTURE=KEY with a letter, digit, SPACE, or arrow name. "
            f"Gestures: {', '.join(GESTURES)}."
        )
    return gesture, key


class HeldKeys:
    def __init__(self, bindings, emit=send_key):
        self.bindings = bindings
        self.emit = emit
        self.held = set()

    def update(self, result):
        active_gestures = set()
        if result is not None:
            active_gestures = {
                categories[0].category_name.lower()
                for categories in result.gestures
                if categories and categories[0].category_name
            }
        desired = {key for gesture, key in self.bindings if gesture in active_gestures}
        self.release(self.held - desired)
        for key in sorted(desired - self.held):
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
