# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.66.0", "pydicom==3.0.2"]
# ///
"""Verify display windows and export framing through a packaged AsterSlice in Chrome."""

import functools
import http.server
import math
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest

from playwright.sync_api import sync_playwright
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage

from browser_anonymization import verify_study_copy
from browser_export import verify_export_framing


def study(root, index, function, windows=None):
    """Reverse file and instance order relative to patient-space order."""
    for z in (2, 1, 0):
        path = root / f"{2-z}.dcm"
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = f"2.25.598101.{index}.{z+1}"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = f"2.25.598101.{index}"
        ds.StudyInstanceUID = "2.25.598101"
        ds.FrameOfReferenceUID = "2.25.598102"
        ds.PatientID = "SYNTHETIC"
        ds.PatientName = "Test^Window"
        ds.Modality = "MR"
        ds.SeriesDescription = "Fractional bands"
        ds.InstanceNumber = 3 - z
        ds.SeriesNumber = index
        ds.Rows = ds.Columns = 80
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, z]
        ds.SliceThickness = 1
        ds.PixelSpacing = [1, 1]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleSlope = "0.125"
        ds.RescaleIntercept = "0"
        if function:
            ds.VOILUTFunction = function
            ds.WindowCenter = "0.5"
            ds.WindowWidth = "0.875"
        base = 2 if z == 1 else 80 + 10 * z
        row = [base + x // 16 for x in range(80)]
        if windows is not None:
            ds.WindowCenter, ds.WindowWidth = windows[z]
            # Keep the signal identical across slices to isolate display mapping.
            row = [2400] * 80  # 2400 * 0.125 = 300
        ds.PixelData = struct.pack("<80H", *row) * 80
        ds.save_as(path, enforce_file_format=True)
    return sorted(root.glob("*.dcm"))


def reference(width, function):
    """Five calibrated bands at 0.25, 0.375, 0.5, 0.625 and 0.75."""
    result = []
    for band in range(5):
        offset = (band - 2) / 8 / width
        level = 1 / (1 + math.exp(-4 * offset)) if function == "SIGMOID" else 0.5 + offset
        result.append([math.floor(255 * level + 0.5)] * 3 + [255])
    return result


class WindowTest(unittest.TestCase):
    def wait(self, page, expression, arg=None):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if page.evaluate(expression, arg):
                return
            page.wait_for_timeout(50)
        self.fail(f"Browser condition did not settle within 12 seconds: {expression}")

    def after_paint(self, page):
        # Event processing can update state before the scheduled canvas draw.
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))")
        return page.evaluate("window.asterSlice.state()")

    def load_study(self, page, url, files):
        page.goto(url)
        self.wait(page, "window.asterSlice?.state().width === innerWidth")
        page.locator("#file-input").set_input_files(files)
        self.wait(page, "window.asterSlice.state().loaded")
        state = self.after_paint(page)
        self.assertEqual(state["indices"][0], 1)
        self.assertEqual(state["tool"], "W/L")
        return state

    def drag_width(self, page, state, width):
        x, y, w, h = state["images"][0]
        page.mouse.move(x + w // 2, y + h // 2)
        page.mouse.down()
        page.mouse.move(x + w // 2 + 25, y + h // 2, steps=5)
        page.mouse.up()
        self.wait(page, "before => window.asterSlice.state().window[1] !== before", width)

    def verify(self, page, url, files, function):
        state = self.load_study(page, url, files)
        width = 0.875 if function else 0.5
        self.assertEqual(state["window"], [0.5, width])
        x, y, w, h = state["images"][0]
        # Sample inside the bands and away from the central crosshair.
        pixels = page.evaluate("""([x,y,w,h]) => {
            const c = document.getElementById('workstation').getContext('2d');
            return [0,1,2,3,4].map(i =>
                Array.from(c.getImageData(x+w*(i+.35)/5, y+h*.33, 1, 1).data));
        }""", [x, y, w, h])
        self.assertEqual(pixels, reference(width, function))
        self.drag_width(page, state, width)
        # 25 pixels at 1% of the initial width. All final values are dyadic.
        self.assertEqual(self.after_paint(page)["window"], [0.5, width * 1.25])

    def verify_follow(self, page, url, root):
        windows = [[300, 600], [1200, 2400], [600, 1200]]
        state = self.load_study(page, url, study(root, 4, "LINEAR_EXACT", windows))
        x, y, w, h = state["images"][0]

        def check(index, expected):
            current = self.after_paint(page)
            self.assertEqual(current["indices"][0], index)
            self.assertEqual(current["window"], expected)
            # LINEAR_EXACT at a constant calibrated signal of 300.
            center, width = expected
            gray = math.floor(255 * (0.5 + (300 - center) / width) + 0.5)
            pixel = page.evaluate("""([x, y]) => Array.from(document.getElementById(
                'workstation').getContext('2d').getImageData(x, y, 1, 1).data)""",
                [x + w // 3, y + h // 3])
            self.assertEqual(pixel, [gray] * 3 + [255])

        def step(delta, start):
            page.mouse.wheel(0, delta)
            self.wait(page, "i => window.asterSlice.state().indices[0] !== i", start)

        check(1, windows[1])
        page.mouse.move(x + w // 2, y + h // 2)
        step(120, 1)
        check(2, windows[2])
        self.drag_width(page, state, windows[2][1])
        # The 1% slope is capped at 4 units/pixel for widths over 400.
        pinned = [600, 1200 + 25 * 4]
        check(2, pinned)
        step(-120, 2)
        check(1, pinned)
        page.keyboard.press("0")
        self.wait(page, "w => window.asterSlice.state().window[1] === w", windows[1][1])
        check(1, windows[1])
        step(-120, 1)
        check(0, windows[0])

    def test_packaged_window(self):
        self.assertTrue((BUNDLE / "consumer/ritk_snap_bg.wasm").is_file())
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=BUNDLE)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/"
                browser = pw.chromium.launch(channel="chrome", headless=True)
                try:
                    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
                    page.set_default_timeout(12000)
                    for i, function in enumerate([None, "LINEAR_EXACT", "SIGMOID"], 1):
                        with self.subTest(function=function), tempfile.TemporaryDirectory() as root:
                            self.verify(page, url, study(Path(root), i, function), function)
                    with self.subTest(case="per-image windows"), tempfile.TemporaryDirectory() as root:
                        self.verify_follow(page, url, Path(root))
                    with self.subTest(case="export framing"), tempfile.TemporaryDirectory() as root:
                        verify_export_framing(self, page, url, Path(root), study)
                    with self.subTest(case="Study anonymization"), tempfile.TemporaryDirectory() as root:
                        for fixture in ("3_head_ct_mridir", "2_head_mri_t2"):
                            with self.subTest(fixture=fixture):
                                verify_study_copy(self, page, url, Path(root), fixture)
                finally:
                    browser.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    BUNDLE = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main(verbosity=2)
