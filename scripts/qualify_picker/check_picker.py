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
# Sample columns [3,17) and rows [2,13). This contains an orientation
# marker and the window centre text, both painted after segmentation.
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


def ct_gray(x, y):
    """Middle plane codes increase by 20 per row, one per column and 10 per plane."""
    code = 10 + 20 * (y // 12 + 2) + (x // 12 + 3)
    # DICOM LINEAR C=160, W=384 spans [-32,351], no half ties.
    return (255 * (code + 32) + 191) // 383


def compose_text(rgb, ink, alpha):
    return tuple((a * alpha + d * (255 - alpha) + 127) // 255
                 for a, d in zip(ink, rgb, strict=True))


class LabelMismatch(RuntimeError):
    """The input cannot produce the observed labelled pixel."""


def check_overlay(base, observed, ids):
    """Require one glyph opacity consistent with both captures at each pixel.

    Source-over applies the label first (180/255 = 12/17), then the
    foreground glyph with one byte of coverage shared by all channels.
    Rounding can hide a coverage of 1 on gray yet reveal it on green.
    Enumerate the exact feasible coverages, without an RGB tolerance.
    """
    require(base.mode == observed.mode == "RGB" and base.size == observed.size == (168, 132),
            "unexpected axial image type or dimensions")
    white, yellow = (255, 255, 255), (255, 255, 160)
    # White centre text is on the right rail below the lateral marker.
    # Determine its extent solely from the pre-import window, including
    # interior points at which the text rounds to the same gray as the CT.
    ink = [(x, y) for y in range(72, 132) for x in range(84, 168)
           if base.getpixel((x, y))[0] == base.getpixel((x, y))[2] != ct_gray(x, y)]
    require(ink, "missing window centre text")
    xs, ys = zip(*ink)
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    foreground = covered = multiple = 0
    centres = {}
    obscured = []
    for y in range(132):
        for x in range(168):
            old, new = base.getpixel((x, y)), observed.getpixel((x, y))
            gray = ct_gray(x, y)
            raw = (gray,) * 3
            label = ids[0] if x < 24 and y < 36 else ids[1] if x >= 120 and y >= 96 else None
            if label is None:
                require(old == new, f"changed background at {(x, y)}")
                if old != raw:
                    color = white if old[0] == old[2] else yellow
                    require(any(compose_text(raw, color, a) == old for a in range(1, 256)),
                            f"invalid CT or foreground annotation at {(x, y)}")
                continue
            foreground += 1
            painted = tuple((12 * c + 5 * gray + 8) // 17 for c in RGB[label])
            opacity = range(256) if left <= x <= right and top <= y <= bottom else (0,)
            feasible = [a for a in opacity if compose_text(raw, white, a) == old
                        and compose_text(painted, white, a) == new]
            if not feasible:
                raise LabelMismatch(f"incorrect label {label} RGB at {(x, y)}")
            covered += 0 not in feasible
            multiple += len(feasible) > 1
            # At even scale all four nearest pixel centres are equidistant.
            if x % 12 in (5, 6) and y % 12 in (5, 6):
                cell = (x // 12, y // 12)
                centres[cell] = centres.get(cell, 0) + 1
                if 0 not in feasible:
                    obscured.append({"pixel": [x, y], "alpha_bytes": feasible})
    require(len(centres) == 18 and set(centres.values()) == {4} and foreground == 18 * 144,
            "incomplete foreground")
    return {"pixels": 168 * 132, "label_pixels": foreground, "overprinted": covered,
            "ambiguous_coverage": multiple, "centre_samples": 4 * len(centres),
            "overprinted_centres": obscured}


def negative_control(base, cancelled, ids):
    """The real cancelled picker frame must fail the positive import oracle."""
    try:
        check_overlay(base, cancelled, ids)
    except LabelMismatch:
        return
    raise RuntimeError("cancelled picker frame passed as an imported mask")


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
        self.save("baseline", initial)
        empty = self.pick(None, "cancel-empty")
        require(empty.crop(IMAGE).tobytes() == base.tobytes() and
                empty.crop(STATUS).tobytes() == initial.crop(STATUS).tobytes(), "cancel changed study")
        negative_control(base, empty.crop(IMAGE), self.ids)
        self.report["cancel_rejected_as_match"] = True
        self.save("cancel-empty", empty)
        loaded = self.pick(masks / f"match.{self.ext}", "match")
        accepted = loaded.crop(IMAGE)
        self.report["overlay"] = check_overlay(base, accepted, self.ids)
        expected = accepted.tobytes()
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
        from check_brush import check_brushes
        check_brushes(self, base, accepted)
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
