"""Exercise the installed AsterSlice Windows picker on the synthetic 20x16x3 kit.

python check_picker.py EXE CASES NEW_OUTPUT
Run on a disposable Windows desktop with Python 3.13, pywin32 and Pillow.
The parent owns a fresh viewer process for each format. The bounded worker
addresses its HWNDs only. No global input, desktop captures or viewer hooks.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import struct
import subprocess
import time

from PIL import Image, ImageChops

if os.name == "nt":
    import win32con as wc
    import win32gui as gui
    import win32process


# 276 px preview, two 4 px gaps and three 240 px panels. The middle
# axial slice fits at 12 px/voxel, x=276 and y=78+(704-104-192)/2=282.
# Sample columns [3,17) and rows [2,13) to avoid edge letters and rulers.
SIZE = (1004, 704)
IMAGE = (312, 306, 480, 438)
STATUS = (0, 678, 425, 704)
LABELS = (442, 58, 742, 114)
SURFACE, NORMAL, ACTIVE = (35, 40, 47), (56, 63, 72), (32, 105, 145)
RGB = {1: (97, 161, 95), 2: (154, 155, 150), 7: (55, 124, 44)}
FORMATS = {
    "nii": (3, (2, 7), ("shift.nii",)),
    "dcm": (4, (1, 2), ("shift.dcm", "wrong-frame.dcm", "missing-frame.dcm")),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def expect_overlay(underlay, ids):
    """Pixel oracle from the two manufactured rectangles and opacity 180/255."""
    result = underlay.copy()
    for box, label in zip(((0, 0, 24, 36), (120, 96, 168, 132)), ids, strict=True):
        # The odd denominator excludes half-way ties. 8 is floor(17/2).
        lut = [(12 * front + 5 * gray + 8) // 17
               for front in RGB[label] for gray in range(256)]
        result.paste(underlay.crop(box).point(lut), box)
    return result


def check_rows(frame, ids, selected):
    for index, (label, y) in enumerate(zip(ids, (72, 100), strict=True)):
        require(frame.getpixel((458, y)) == RGB[label], f"wrong swatch for label {label}")
        color = ACTIVE if index == selected else NORMAL
        require(frame.getpixel((446, y)) == color, f"wrong highlight for label {label}")


def text_width(status):
    bounds = ImageChops.difference(status, Image.new("RGB", status.size, SURFACE)).getbbox()
    require(bounds, "empty status")
    return bounds[2] - bounds[0]


def check_diagnostics(errors):
    # The two frame-identity failures deliberately have the same redacted
    # diagnostic. A displaced plane has the same load-failure prefix only.
    if "shift.dcm" in errors:
        geometry, wrong, absent = (errors[k] for k in FORMATS["dcm"][2])
        require(wrong.tobytes() == absent.tobytes(), "frame failures disagree")
        require(wrong.tobytes() != geometry.tobytes(), "frame and geometry errors coincide")
        prefix = (0, 0, 96, wrong.height)
        require(wrong.crop(prefix).tobytes() == geometry.crop(prefix).tobytes(),
                "different DICOM failure prefixes")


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
        require(foreign_api(user, "SetThreadDpiAwarenessContext", handle, handle)(-4),
                "per-monitor client coordinates unavailable")
        self.dpi = foreign_api(user, "GetDpiForWindow", word, handle)
        self.print_client = foreign_api(user, "PrintWindow", ct.c_int, handle, handle, word)
        self.message = foreign_api(user, "SendMessageW", ct.c_ssize_t,
                                   handle, word, ct.c_size_t, handle)
        self.new_dc = foreign_api(gdi, "CreateCompatibleDC", handle, handle)
        self.delete_dc = foreign_api(gdi, "DeleteDC", ct.c_int, handle)
        self.new_dib = foreign_api(gdi, "CreateDIBSection", handle, handle, handle,
                                   word, ct.POINTER(handle), handle, word)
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
            return Image.frombytes("RGB", SIZE, ct.string_at(data, 4*w*h), "raw", "BGRX")
        finally:
            if previous:
                self.select(dc, previous)
            if bitmap:
                self.delete(bitmap)
            self.delete_dc(dc)

    def fill(self, edit, path):
        text = ct.create_unicode_buffer(str(path))
        require(self.message(edit, wc.WM_SETTEXT, 0, text), "filename edit refused path")
        result = ct.create_unicode_buffer(32768)
        self.message(edit, wc.WM_GETTEXT, len(result), result)
        require(result.value == str(path), "dialog filename readback mismatch")


def wait(description, probe):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        result = probe()
        if result:
            return result
        time.sleep(0.08)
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
    buttons = {gui.GetDlgCtrlID(h): h for h in controls if gui.GetClassName(h) == "Button"}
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


class Journey:
    def __init__(self, pid, ext, folder):
        self.pid, self.ext, self.folder = pid, ext, folder
        self.client = Client()
        self.row, self.ids, self.bad = FORMATS[ext]
        self.report = {"format": ext, "pid": pid, "ids": self.ids, "axial_crop": IMAGE,
                       "dialog_events": [], "checks": []}
        self.last = None
        self.hwnd = wait("visible AsterSlice window", lambda: next((
            h for h in windows(pid) if gui.GetClassName(h) == "MoiraiWindow"
            and gui.GetWindowText(h) == "AsterSlice"), None))
        _, _, w, h = gui.GetClientRect(self.hwnd)
        x0, y0, x1, y1 = gui.GetWindowRect(self.hwnd)
        gui.SetWindowPos(self.hwnd, 0, 0, 0, x1-x0-w+SIZE[0], y1-y0-h+SIZE[1],
                         wc.SWP_NOZORDER | wc.SWP_NOACTIVATE)
        self.report.update(client_size=SIZE, dpi=self.client.dpi(self.hwnd))
        self.record("viewer-ready")

    def record(self, phase):
        self.report["phase"] = phase
        (self.folder / "events.json").write_text(json.dumps(self.report, indent=2), encoding="utf-8")

    def frame(self, description, accept):
        def probe():
            require(owned_by(self.hwnd, self.pid), "viewer exited during " + description)
            frame = self.client.frame(self.hwnd)
            self.last = frame
            return frame if accept(frame) else None
        return wait(description, probe)

    def click(self, x, y):
        require(owned_by(self.hwnd, self.pid), "lost viewer")
        point = x | (y << 16)
        gui.PostMessage(self.hwnd, wc.WM_LBUTTONDOWN, wc.MK_LBUTTON, point)
        gui.PostMessage(self.hwnd, wc.WM_LBUTTONUP, 0, point)

    def dialogs(self):
        return [h for h in windows(self.pid) if gui.GetClassName(h) == "#32770"]

    def pick(self, path, step):
        self.record(step)
        require(not self.dialogs(), "unexpected dialog before File")
        self.click(25, 15)
        self.frame("File menu", lambda im: im.getpixel((11, 15)) == ACTIVE
                   and im.getpixel((12, 128)) == NORMAL)
        self.click(90, 44 + self.row * 28)
        dialogs = wait("visible common file dialog", self.dialogs)
        require(len(dialogs) == 1, "ambiguous file dialog")
        dialog = dialogs[0]
        event = {"step": step, "window": dialog, "visible": True}
        self.report["dialog_events"].append(event)
        self.record(step + "-dialog")
        try:
            edit, buttons = wait("common filename and buttons",
                                 lambda: picker_controls(self.pid, dialog))
        except TimeoutError:
            event["controls"] = [[gui.GetClassName(h), gui.GetDlgCtrlID(h)]
                                 for h in windows(self.pid, dialog)][:48]
            self.record(step + "-unrecognized-dialog")
            raise
        if path is not None:
            require(owned_by(edit, self.pid), "lost filename control")
            self.client.fill(edit, path)
            event["filename_verified"] = path.name
        button = buttons[wc.IDCANCEL if path is None else wc.IDOK]
        require(owned_by(button, self.pid) and gui.IsWindowEnabled(button), "dialog action unavailable")
        event["action"] = "Cancel" if path is None else "Open"
        self.record(step + "-confirmed-input")
        gui.PostMessage(button, wc.BM_CLICK, 0, 0)
        wait("file dialog did not close", lambda: not self.dialogs())
        event["closed"] = True
        self.record(step + "-returned")
        # Menu closure proves this is a post-dialog render, even after Cancel.
        return self.frame("return to viewer", lambda im: im.getpixel((11, 15)) == SURFACE)

    def rows(self, active):
        self.click(460, 15)
        frame = self.frame("Labels menu", lambda im: im.getpixel((446, 15)) == ACTIVE)
        check_rows(frame, self.ids, active)
        return frame.crop(LABELS)

    def select_second(self):
        self.click(510, 100)
        return self.frame("select second label", lambda im: im.getpixel((446, 15)) == SURFACE)

    def tile(self, step, frame, rows):
        image, status = frame.crop(IMAGE), frame.crop(STATUS)
        tile = Image.new("RGB", (468, image.height + status.height), SURFACE)
        tile.paste(image, (0, 0))
        if rows is not None:
            tile.paste(rows, (image.width, 0))
        tile.paste(status, (0, image.height))
        tile.save(self.folder / f"{step}.png")
        return image, status

    def save(self, step, frame, rows=None):
        image, status = self.tile(step, frame, rows)
        self.report["checks"].append({"case": step, "axial_sha256": digest(image.tobytes()),
                                      "status_sha256": digest(status.tobytes())})
        self.record(step + "-checked")

    def run(self, masks):
        # Resizing first stretches the retained frame. Require both fresh
        # letterbox edges so the old image cannot become the underlay oracle.
        initial = self.frame("synthetic grayscale study", lambda im:
                             im.getpixel((11, 15)) == SURFACE and
                             im.getpixel((390, 281)) == im.getpixel((390, 474)) == (0, 0, 0) and
                             im.getpixel((390, 282))[0] > 0 and im.getpixel((390, 473))[0] > 0 and
                             im.getpixel((318, 312))[0] < im.getpixel((450, 420))[0])
        base = initial.crop(IMAGE)
        r, g, b = base.crop((0, 0, 120, 132)).split()
        require(r.tobytes() == g.tobytes() == b.tobytes(), "non-grayscale baseline")
        expected = expect_overlay(base, self.ids).tobytes()
        self.save("baseline", initial)
        empty = self.pick(None, "cancel-empty")
        require(empty.crop(IMAGE).tobytes() == base.tobytes() and
                empty.crop(STATUS).tobytes() == initial.crop(STATUS).tobytes(), "cancel changed study")
        self.save("cancel-empty", empty)
        loaded = self.pick(masks / f"match.{self.ext}", "match")
        require(loaded.crop(IMAGE).tobytes() == expected, "incorrect imported overlay")
        self.save("match", loaded, self.rows(0))
        chosen = self.select_second()
        selected_status = chosen.crop(STATUS)
        success = loaded.crop(STATUS)
        require(selected_status.tobytes() != success.tobytes(), "selection status unchanged")
        cancelled = self.pick(None, "cancel-loaded")
        require(cancelled.crop(IMAGE).tobytes() == expected and
                cancelled.crop(STATUS).tobytes() == selected_status.tobytes(), "cancel changed labels")
        second = self.rows(1)
        self.save("cancel-loaded", cancelled, second)
        errors = {}
        for name in self.bad:
            # A fresh selection normalizes the status before each attempt.
            # Reimporting the same voxels would reset selection to row one.
            chosen = self.select_second()
            require(chosen.crop(STATUS).tobytes() == selected_status.tobytes(), "selection lost")
            rejected = self.pick(masks / name, name)
            status = rejected.crop(STATUS)
            require(text_width(status) > max(text_width(success), text_width(selected_status)),
                    "missing rejection diagnostic for " + name)
            require(rejected.crop(IMAGE).tobytes() == expected, "replaced overlay on " + name)
            rows = self.rows(1)
            require(rows.tobytes() == second.tobytes(), "changed label rows on " + name)
            self.save(name, rejected, rows)
            errors[name] = status
        check_diagnostics(errors)
        self.select_second()
        self.record("verified")
        gui.PostMessage(self.hwnd, wc.WM_CLOSE, 0, 0)


def drive(pid, ext, cases, folder):
    journey = Journey(pid, ext, folder)
    try:
        journey.run(cases / "masks")
    except Exception:
        if journey.last is not None:
            journey.tile("last-client", journey.last, journey.last.crop(LABELS))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("exe", "cases", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    require(os.name == "nt" and ct.sizeof(ct.c_void_p) == 8, "requires x64 Windows")
    exe, cases = args.exe.resolve(strict=True), args.cases.resolve(strict=True)
    inputs = {f"study/slice-{n}.dcm" for n in (1, 2, 3)}
    for ext, (_, _, bad) in FORMATS.items():
        inputs.update(f"masks/{name}" for name in (f"match.{ext}", *bad))
    require({f.relative_to(cases).as_posix() for f in cases.rglob("*") if f.is_file()} == inputs,
            "expected the isolated nine-file synthetic picker kit")
    report = {"executable_sha256": digest(exe.read_bytes()), "os": platform.platform(),
              "cases": {p: digest((cases / p).read_bytes()) for p in sorted(inputs)}, "passed": []}
    output = args.output.resolve()
    output.mkdir(parents=True)
    for ext in FORMATS:
        folder = output / ext
        folder.mkdir()
        # The supervising parent can still close the viewer if a synchronous
        # Windows call such as PrintWindow blocks in the UI worker.
        with subprocess.Popen([exe, cases / "study"], cwd=exe.parent,
                              creationflags=subprocess.CREATE_NO_WINDOW) as viewer:
            try:
                worker = multiprocessing.get_context("spawn").Process(
                    target=drive, args=(viewer.pid, ext, cases, folder))
                worker.start()
                worker.join(60)
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
                    raise TimeoutError(f"Windows picker {ext} exceeded 60s")
                require(worker.exitcode == 0, f"Windows picker {ext} failed")
                require(viewer.wait(timeout=5) == 0, "viewer did not exit successfully")
            finally:
                if viewer.poll() is None:
                    viewer.kill()
        report["passed"].append(ext)
    (output / "verified.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
