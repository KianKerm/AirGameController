"""Foreground-window gating and emergency disarm for Windows keyboard output."""

import ctypes
from ctypes import wintypes
import os

from PySide6.QtCore import QAbstractNativeEventFilter

from airgamecontroller.gesture_keys import GestureKeys, MOUSE_BUTTONS


HOTKEY_ID = 1
HOTKEY_TEXT = "Ctrl+Shift+F11"


class WindowsInput:
    def __init__(self):
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        for name, args, result in (
            ("EnumWindows", (self.enum_proc, wintypes.LPARAM), wintypes.BOOL),
            ("GetForegroundWindow", (), wintypes.HWND),
            ("GetCursorPos", (ctypes.POINTER(wintypes.POINT),), wintypes.BOOL),
            ("WindowFromPoint", (wintypes.POINT,), wintypes.HWND),
            ("GetAncestor", (wintypes.HWND, wintypes.UINT), wintypes.HWND),
            ("IsWindow", (wintypes.HWND,), wintypes.BOOL),
            ("IsWindowVisible", (wintypes.HWND,), wintypes.BOOL),
            ("GetWindowThreadProcessId", (wintypes.HWND, ctypes.POINTER(wintypes.DWORD)), wintypes.DWORD),
            ("GetWindowTextLengthW", (wintypes.HWND,), ctypes.c_int),
            ("GetWindowTextW", (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int), ctypes.c_int),
            ("RegisterHotKey", (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT), wintypes.BOOL),
            ("UnregisterHotKey", (wintypes.HWND, ctypes.c_int), wintypes.BOOL),
        ):
            function = getattr(self.api, name)
            function.argtypes = args
            function.restype = result

    def windows(self):
        choices = []

        @self.enum_proc
        def visit(hwnd, _):
            if self.api.IsWindowVisible(hwnd) and self.pid(hwnd) != os.getpid():
                title = ctypes.create_unicode_buffer(self.api.GetWindowTextLengthW(hwnd) + 1)
                if self.api.GetWindowTextW(hwnd, title, len(title)):
                    choices.append((title.value, (hwnd, self.pid(hwnd))))
            return True

        self.api.EnumWindows(visit, 0)
        return sorted(choices, key=lambda item: item[0].casefold())

    def pid(self, hwnd):
        pid = wintypes.DWORD()
        self.api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    def exists(self, target):
        hwnd, pid = target
        return bool(self.api.IsWindow(hwnd)) and self.pid(hwnd) == pid

    def focused(self, target):
        return self.api.GetForegroundWindow() == target[0]

    def pointer_over(self, target):
        position = wintypes.POINT()
        if not self.api.GetCursorPos(ctypes.byref(position)):
            return False
        hwnd = self.api.WindowFromPoint(position)
        return bool(hwnd) and self.api.GetAncestor(hwnd, 2) == target[0]  # GA_ROOT

    def register_stop(self, hwnd):
        modifiers = 0x0002 | 0x0004 | 0x4000  # Ctrl, Shift, no repeat
        return bool(self.api.RegisterHotKey(hwnd, HOTKEY_ID, modifiers, 0x7A))

    def unregister_stop(self, hwnd):
        self.api.UnregisterHotKey(hwnd, HOTKEY_ID)


class StopEventFilter(QAbstractNativeEventFilter):
    def __init__(self, hwnd, stop):
        super().__init__()
        self.hwnd = hwnd
        self.stop = stop

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.wParam == HOTKEY_ID and msg.hWnd == self.hwnd:
                self.stop()
                return True, 0
        return False, 0


class GameControls:
    def __init__(self, platform, emit=None):
        self.platform = platform
        self.emit = emit
        self.keys = GestureKeys(())
        self.target = None
        self.has_mouse = False
        self.status = "Keyboard output disarmed"

    def arm(self, target, bindings):
        self.disarm()
        if self.keys.held:
            raise RuntimeError("Could not release previous keys. Try disarming again.")
        if not target or not self.platform.exists(target):
            raise ValueError("Select an open program window.")
        if not bindings:
            raise ValueError("Save at least one gesture binding.")
        self.keys = GestureKeys(bindings) if self.emit is None else GestureKeys(bindings, self.emit)
        self.target = target
        self.has_mouse = any(binding.key in MOUSE_BUTTONS for binding in self.keys.bindings)
        self.status = "Output on | Waiting for selected program focus"

    def disarm(self, reason="Keyboard output disarmed"):
        self.target = None
        self.status = reason
        try:
            self.keys.release(self.keys.held)
        except RuntimeError as error:
            self.status = f"{reason}. {error}"

    def tick(self, scores, timestamp):
        if not self.target:
            if self.keys.held:
                self.disarm(self.status)
            return
        if not self.platform.exists(self.target):
            self.disarm("Output off: selected program closed")
        elif scores is None:
            self.disarm("Output off: camera or recognition unavailable")
        else:
            try:
                if self.platform.focused(self.target):
                    allow_mouse = not self.has_mouse or self.platform.pointer_over(self.target)
                    self.keys.update_scores(scores, timestamp, allow_mouse=allow_mouse)
                    status = "Output active" if allow_mouse else "Output active | Mouse paused outside selected window"
                    self.status = f"{status} | Stop: {HOTKEY_TEXT}"
                else:
                    self.keys.release(self.keys.held)
                    self.keys.active.clear()
                    self.keys.next_transition.clear()
                    self.status = "Output on | Waiting for selected program focus"
            except RuntimeError as error:
                self.disarm(f"Output off: {error}")
