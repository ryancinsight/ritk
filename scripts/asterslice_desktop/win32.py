"""Target only the visible AsterSlice window of the test process."""
import ctypes as c
import os
import time
from ctypes import wintypes as w
from PIL import ImageGrab
from windows.check_aster_launch import viewer_window, wait_for_window

user = c.WinDLL("user32", use_last_error=True)
user.GetClientRect.argtypes = user.GetWindowRect.argtypes = [w.HWND, c.POINTER(w.RECT)]
user.SetWindowPos.argtypes = [w.HWND, w.HWND, c.c_int, c.c_int, c.c_int, c.c_int, w.UINT]
user.GetForegroundWindow.restype = w.HWND
user.SetForegroundWindow.argtypes = [w.HWND]
user.ClientToScreen.argtypes = [w.HWND, c.POINTER(w.POINT)]
user.WindowFromPoint.argtypes = [w.POINT]
user.WindowFromPoint.restype = w.HWND
user.SetCursorPos.argtypes = [c.c_int, c.c_int]
user.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]


def require(result):
    if not result:
        raise c.WinError(c.get_last_error())


class Windows:
    def __init__(self, app):
        if os.getenv("RUNNER_ENVIRONMENT") != "github-hosted":
            raise RuntimeError("require disposable hosted Windows desktop")
        self.app = app
        self.hwnd = wait_for_window(app)
        user.SetForegroundWindow(self.owned())
        deadline = time.monotonic() + 5
        while user.GetForegroundWindow() != self.owned():
            if time.monotonic() >= deadline:
                raise RuntimeError("AsterSlice did not receive foreground input")
            time.sleep(.05)

    def owned(self):
        if self.app.poll() is not None or viewer_window(self.app.pid) != self.hwnd:
            raise RuntimeError("AsterSlice window changed")
        return self.hwnd

    def resize(self, width, height):
        outer, client = w.RECT(), w.RECT()
        require(user.GetWindowRect(self.owned(), c.byref(outer)))
        require(user.GetClientRect(self.hwnd, c.byref(client)))
        require(user.SetWindowPos(self.hwnd, None, 0, 0,
                                  width + outer.right - outer.left - client.right,
                                  height + outer.bottom - outer.top - client.bottom, 0))

        # WM_MOUSEMOVE activates its pane, including movement synthesized by
        # the window manager during resize. Keep the cursor inside P1 at both
        # sizes so it cannot redirect the following key to another acquisition.
        point = w.POINT(276 + (width - 276 - 8) // 6, height // 2)
        require(user.ClientToScreen(self.owned(), c.byref(point)))
        if user.WindowFromPoint(point) != self.owned():
            raise RuntimeError("AsterSlice client obscured after resize")
        require(user.SetCursorPos(point.x, point.y))

    def capture(self):
        return ImageGrab.grab(window=self.owned())

    def key(self, letter):
        if user.GetForegroundWindow() != self.owned():
            raise RuntimeError("AsterSlice lost foreground input")
        code = 9 if letter == "Tab" else ord(letter.upper())
        scan = user.MapVirtualKeyW(code, 0)
        for message, flags in [(0x100, 0), (0x101, 3 << 30)]:
            require(user.PostMessageW(self.owned(), message, code, flags | scan << 16 | 1))

    def close(self):
        require(user.PostMessageW(self.owned(), 0x10, 0, 0))
