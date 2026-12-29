"""Drive the viewer's own native window and Windows common folder dialogs.

Adapted from the RITK installed label qualification at 2ca59aa97. Only
interact with windows of the separately launched synthetic test process.
Client frames exclude the desktop and common dialog contents.
"""

from __future__ import annotations

import ctypes as ct
import json
import multiprocessing
import os
import struct
import subprocess
import time

from PIL import Image

if os.name == "nt":
    import win32con as wc
    import win32gui as gui
    import win32process


SIZE = (1004, 704)
SURFACE, NORMAL, ACTIVE = (35, 40, 47), (56, 63, 72), (32, 105, 145)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def foreign_api(library, name, result, *args):
    call = getattr(library, name)
    call.restype, call.argtypes = result, args
    return call


class Client:
    """Client-only, top-down 32-bit DIB. The Moirai host handles WM_PRINTCLIENT."""

    def __init__(self):
        user = ct.WinDLL("user32", use_last_error=True)
        gdi = ct.WinDLL("gdi32", use_last_error=True)
        handle, word = ct.c_void_p, ct.c_uint
        # Match the viewer thread's per-monitor DPI context in this worker.
        require(
            foreign_api(user, "SetThreadDpiAwarenessContext", handle, handle)(-4),
            "per-monitor client coordinates unavailable",
        )
        self.dpi = foreign_api(user, "GetDpiForWindow", word, handle)
        self.print_client = foreign_api(
            user, "PrintWindow", ct.c_int, handle, handle, word
        )
        self.message = foreign_api(
            user, "SendMessageW", ct.c_ssize_t, handle, word, ct.c_size_t, handle
        )
        self.new_dc = foreign_api(gdi, "CreateCompatibleDC", handle, handle)
        self.delete_dc = foreign_api(gdi, "DeleteDC", ct.c_int, handle)
        self.new_dib = foreign_api(
            gdi,
            "CreateDIBSection",
            handle,
            handle,
            handle,
            word,
            ct.POINTER(handle),
            handle,
            word,
        )
        self.select = foreign_api(gdi, "SelectObject", handle, handle, handle)
        self.delete = foreign_api(gdi, "DeleteObject", ct.c_int, handle)
        self.flush = foreign_api(gdi, "GdiFlush", ct.c_int)

    def frame(self, hwnd):
        w, h = SIZE
        require(gui.GetClientRect(hwnd) == (0, 0, w, h), "client geometry changed")
        # BITMAPINFOHEADER + one unused RGBQUAD. BI_RGB, negative height.
        info = ct.create_string_buffer(struct.pack("<IiiHH", 40, w, -h, 1, 32), 44)
        data = ct.c_void_p()
        dc = self.new_dc(None)
        require(dc, "CreateCompatibleDC failed")
        bitmap = previous = None
        try:
            bitmap = self.new_dib(dc, info, 0, ct.byref(data), None, 0)
            require(bitmap and data.value, "CreateDIBSection failed")
            previous = self.select(dc, bitmap)
            require(previous, "SelectObject failed")
            require(self.print_client(hwnd, dc, 1), "PrintWindow(PW_CLIENTONLY) failed")
            require(self.flush(), "GdiFlush failed")
            return Image.frombytes(
                "RGB", SIZE, ct.string_at(data, 4 * w * h), "raw", "BGRX"
            )
        finally:
            if previous:
                self.select(dc, previous)
            if bitmap:
                self.delete(bitmap)
            self.delete_dc(dc)

    def fill(self, edit, path):
        text = ct.create_unicode_buffer(str(path))
        require(
            self.message(edit, wc.WM_SETTEXT, 0, text), "filename edit refused path"
        )
        result = ct.create_unicode_buffer(32768)
        self.message(edit, wc.WM_GETTEXT, len(result), result)
        require(result.value == str(path), "dialog filename readback mismatch")


def wait(description, probe, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = probe()
        if result:
            return result
        time.sleep(0.015)
    raise TimeoutError(description)


def owned_by(hwnd, pid):
    return gui.IsWindow(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid


def windows(pid, parent=None):
    handles = []

    def collect(hwnd, unused):
        if owned_by(hwnd, pid) and gui.IsWindowVisible(hwnd):
            handles.append(hwnd)
        return True

    if parent is None:
        gui.EnumWindows(collect, None)
    else:
        gui.EnumChildWindows(parent, collect, None)
    return handles


def picker_controls(pid, dialog):
    controls = windows(pid, dialog)
    buttons = {
        gui.GetDlgCtrlID(h): h for h in controls if gui.GetClassName(h) == "Button"
    }
    # Win32 common-dialog filename combo (cmb13) or standalone edit (edt1).
    # Ignore the shell search and address editors, including their descendants.
    edits = []
    for edit in controls:
        if gui.GetClassName(edit) != "Edit" or not gui.IsWindowEnabled(edit):
            continue
        parent = edit
        while parent and parent != dialog:
            if gui.GetDlgCtrlID(parent) in (1148, 1152):
                edits.append(edit)
                break
            parent = gui.GetParent(parent)
    if len(edits) == 1 and wc.IDOK in buttons and wc.IDCANCEL in buttons:
        return edits[0], buttons
    return None


class Viewer:
    def __init__(self, pid, folder):
        self.pid, self.folder = pid, folder
        self.client = Client()
        self.report = {"pid": pid, "dialog_events": [], "checks": []}
        self.last = None
        self.hwnd = wait(
            "visible AsterSlice window",
            lambda: next(
                (
                    h
                    for h in windows(pid)
                    if gui.GetClassName(h) == "MoiraiWindow"
                    and gui.GetWindowText(h) == "AsterSlice"
                ),
                None,
            ),
        )
        _, _, w, h = gui.GetClientRect(self.hwnd)
        x0, y0, x1, y1 = gui.GetWindowRect(self.hwnd)
        gui.SetWindowPos(
            self.hwnd,
            0,
            0,
            0,
            x1 - x0 - w + SIZE[0],
            y1 - y0 - h + SIZE[1],
            wc.SWP_NOZORDER | wc.SWP_NOACTIVATE,
        )
        self.report.update(client_size=SIZE, dpi=self.client.dpi(self.hwnd))
        self.record("viewer-ready")

    def record(self, phase):
        self.report["phase"] = phase
        (self.folder / "events.json").write_text(
            json.dumps(self.report, indent=2), encoding="utf-8"
        )

    def frame(self, description, accept):
        def probe():
            require(
                owned_by(self.hwnd, self.pid), "viewer exited during " + description
            )
            frame = self.client.frame(self.hwnd)
            self.last = frame
            return frame if accept(frame) else None

        # A complete 409-image JPEG 2000 CT can spend more than ten seconds
        # decoding on the runner. launch() still limits the whole case to 60 s.
        return wait(description, probe, timeout=30)

    def click(self, x, y):
        require(owned_by(self.hwnd, self.pid), "lost viewer")
        point = x | (y << 16)
        gui.PostMessage(self.hwnd, wc.WM_LBUTTONDOWN, wc.MK_LBUTTON, point)
        gui.PostMessage(self.hwnd, wc.WM_LBUTTONUP, 0, point)

    def dialogs(self):
        return [h for h in windows(self.pid) if gui.GetClassName(h) == "#32770"]

    def pick(self, path, step, *, add=False):
        self.record(step)
        require(not self.dialogs(), "unexpected dialog before File")
        self.click(25, 15)
        self.frame(
            "File menu",
            lambda im: (
                im.getpixel((11, 15)) == ACTIVE and im.getpixel((12, 128)) == NORMAL
            ),
        )
        self.click(90, 44 + int(add) * 28)
        return self.choose_folder(path, step, 11)

    def choose_folder(self, path, step, tab_x):
        dialogs = wait("visible common folder dialog", self.dialogs)
        require(len(dialogs) == 1, "ambiguous folder dialog")
        dialog = dialogs[0]
        event = {"step": step, "window": dialog, "visible": True}
        self.report["dialog_events"].append(event)
        self.record(step + "-dialog")
        try:
            edit, buttons = wait(
                "common filename and buttons", lambda: picker_controls(self.pid, dialog)
            )
        except TimeoutError:
            event["controls"] = [
                [gui.GetClassName(h), gui.GetDlgCtrlID(h)]
                for h in windows(self.pid, dialog)
            ][:48]
            self.record(step + "-unrecognized-dialog")
            raise
        if path is not None:
            require(owned_by(edit, self.pid), "lost filename control")
            self.client.fill(edit, path)
            event["filename_verified"] = path.name
        button = buttons[wc.IDCANCEL if path is None else wc.IDOK]
        require(
            owned_by(button, self.pid) and gui.IsWindowEnabled(button),
            "dialog action unavailable",
        )
        event["action"] = "Cancel" if path is None else "Open"
        self.record(step + "-confirmed-input")
        gui.PostMessage(button, wc.BM_CLICK, 0, 0)
        wait("folder dialog did not close", lambda: not self.dialogs())
        event["closed"] = True
        self.record(step + "-returned")
        # Menu closure proves this is a post-dialog render, even after Cancel.
        return self.frame(
            "return to viewer", lambda im: im.getpixel((tab_x, 15)) == SURFACE
        )

    def key(self, code):
        require(owned_by(self.hwnd, self.pid), "lost viewer")
        gui.PostMessage(self.hwnd, wc.WM_KEYDOWN, code, 1)
        gui.PostMessage(self.hwnd, wc.WM_KEYUP, code, -1073741823)

    def close(self):
        require(owned_by(self.hwnd, self.pid), "lost viewer")
        gui.PostMessage(self.hwnd, wc.WM_CLOSE, 0, 0)


def launch(exe, exercise, args, paths=()):
    """Bound synchronous calls in a child and always close its own viewer."""
    with subprocess.Popen(
        [exe, *paths], cwd=exe.parent, creationflags=subprocess.CREATE_NO_WINDOW
    ) as process:
        try:
            worker = multiprocessing.get_context("spawn").Process(
                target=exercise, args=(process.pid, *args)
            )
            worker.start()
            worker.join(60)
            if worker.is_alive():
                worker.kill()
                worker.join(5)
                raise TimeoutError("Windows app check exceeded 60 seconds")
            require(worker.exitcode == 0, "Windows app check failed")
            require(process.wait(timeout=5) == 0, "viewer did not exit successfully")
        finally:
            if process.poll() is None:
                process.kill()
