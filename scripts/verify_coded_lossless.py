# /// script
# requires-python = ">=3.11"
# dependencies = ["imagecodecs==2026.11.11", "pydicom==3.0.2", "numpy==2.3.5", "playwright==1.66.1"]
# ///
"""Exercise the packaged workstation with both public MRI-DIR volumes.

Compress the original signed samples independently with OpenJPEG. Compare the
uncompressed ZIP with the independent decode. With --lossy, require changed
values at compression and exact agreement with the decoded images at export.
"""
import argparse
import functools
import http.server
import threading
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import imagecodecs
import numpy as np
from playwright.sync_api import sync_playwright
from pydicom import dcmread
from pydicom.encaps import encapsulate
from pydicom.uid import ExplicitVRLittleEndian, JPEG2000, JPEG2000Lossless

from browser_window import WindowTest


def prepare(case, fixture, count, root, lossy):
    folder = Path(__file__).resolve().parents[1] / "test_data" / fixture / "DICOM"
    sources = sorted(folder.glob("*.dcm"))
    case.assertEqual(len(sources), count)
    reference = {}
    changed = 0
    for path in sources:
        image = dcmread(path)
        pixels = image.pixel_array
        stream = imagecodecs.jpeg2k_encode(
            pixels, reversible=not lossy, codecformat="J2K", bitspersample=image.BitsStored,
            numthreads=1, **({"level": 25} if lossy else {}),
        )
        decoded = imagecodecs.jpeg2k_decode(stream, numthreads=1)
        case.assertEqual(decoded.dtype, pixels.dtype)
        case.assertEqual(decoded.shape, pixels.shape)
        changed += np.count_nonzero(decoded != pixels)
        if lossy:
            image.LossyImageCompression = "01"
            image.LossyImageCompressionMethod = "ISO_15444_1"
            image.LossyImageCompressionRatio = format(pixels.nbytes / len(stream), ".8g")
        image.PixelData = encapsulate([stream])
        image["PixelData"].VR = "OB"
        image["PixelData"].is_undefined_length = True
        image.file_meta.TransferSyntaxUID = JPEG2000 if lossy else JPEG2000Lossless
        image.save_as(root / path.name, enforce_file_format=True)
        reference[int(image.InstanceNumber)] = (root / path.name, decoded)
    case.assertEqual(changed > 0, lossy)
    case.assertEqual(len(reference), count)
    return reference


def verify(case, reference, archive, lossy):
    case.assertEqual(len(archive.namelist()), len(reference))
    studies, series, instances = set(), set(), set()
    samples = 0
    for name in archive.namelist():
        copy = dcmread(BytesIO(archive.read(name)))
        path, decoded = reference.pop(int(copy.InstanceNumber))
        source = dcmread(path, stop_before_pixels=True)
        case.assertEqual(copy.file_meta.TransferSyntaxUID, ExplicitVRLittleEndian)
        case.assertEqual(copy["PixelData"].VR, "OW")
        case.assertEqual(copy.PixelData, decoded.tobytes())
        np.testing.assert_array_equal(copy.pixel_array, decoded)
        case.assertEqual("review only" in copy.get("DerivationDescription", ""), lossy)
        for key in (
            "LossyImageCompression", "LossyImageCompressionRatio", "LossyImageCompressionMethod",
            "Modality", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
            "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation", "SeriesNumber",
            "WindowCenter", "WindowWidth", "RescaleSlope", "RescaleIntercept", "StudyDate",
            "StudyTime", "Rows", "Columns", "PhotometricInterpretation",
        ):
            case.assertEqual(copy.get(key), source.get(key), key)
            case.assertEqual(key in copy, key in source, key)
        case.assertEqual(str(copy.PatientName), "S2-99-017")
        case.assertEqual(copy.PatientID, "S2-99-017")
        case.assertFalse(any(e.tag.is_private for e in copy.iterall()))
        case.assertEqual(copy.file_meta.MediaStorageSOPInstanceUID, copy.SOPInstanceUID)
        for key, values in (("StudyInstanceUID", studies), ("SeriesInstanceUID", series),
                            ("SOPInstanceUID", instances)):
            case.assertNotEqual(copy.get(key), source.get(key))
            values.add(copy.get(key))
        samples += decoded.size
    case.assertFalse(reference)
    case.assertEqual((len(studies), len(series), len(instances)), (1, 1, len(archive.namelist())))
    return samples


def exercise(page, url, fixture, count, capture, lossy, mask):
    case = WindowTest()
    with TemporaryDirectory() as root:
        reference = prepare(case, fixture, count, Path(root), lossy)
        page.goto(url)
        case.wait(page, "window.asterSlice?.state().width === innerWidth")
        page.locator("#file-input").set_input_files(sorted(Path(root).glob("*.dcm")))
        case.wait(page, "n => window.asterSlice.state().counts[0] === n", count)
        state = case.after_paint(page)
        case.assertTrue(state["loaded"])
        case.assertEqual(state["counts"], [count, 512, 512])
        case.assertFalse(state["maskBurnedText"])
        page.mouse.click(300, 15)
        page.mouse.click(320, 44)
        case.after_paint(page)
        page.keyboard.type("S2-99-017")
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        if mask:
            page.keyboard.press("F2")
            case.assertTrue(case.after_paint(page)["maskBurnedText"])
            # A setting change invalidates the previous confirmation.
            page.keyboard.press("Enter")
            case.assertFalse(case.after_paint(page)["exportAvailable"])
        dialog = {"x": 460, "y": 309, "width": 520, "height": 282}
        if capture:
            page.screenshot(path=capture / f"{fixture}-review.png", clip=dialog)
        with page.expect_download() as event:
            page.keyboard.press("Enter")
        case.assertTrue(case.after_paint(page)["exportAvailable"])
        if capture:
            page.screenshot(path=capture / f"{fixture}-conversion.png", clip=dialog)
        case.assertEqual("Review-Only" in event.value.suggested_filename, lossy)
        case.assertEqual("Masked-Review" in event.value.suggested_filename, mask)
        case.assertIn("Check-Clock", event.value.suggested_filename)
        with ZipFile(event.value.path()) as archive:
            samples = verify(case, reference, archive, lossy)
        case.assertEqual(samples, count * 512 * 512)
        page.keyboard.press("Escape")
        page.mouse.click(300, 15)
        page.mouse.click(320, 72)
        state = case.after_paint(page)
        case.assertFalse(state["exportAvailable"])
        case.assertTrue(state["loaded"])
        case.assertEqual(state["counts"], [count, 512, 512])
        print(f"{fixture} verified {count} images and {samples} stored pixels", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--lossy", action="store_true", help="use irreversible JPEG 2000")
    parser.add_argument("--mask", action="store_true", help="check local OCR on these unmarked images")
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    if not (bundle / "consumer/ritk_snap_bg.wasm").is_file():
        parser.error("provide the packaged AsterSlice directory")
    if args.capture_dir:
        args.capture_dir.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=bundle)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                for fixture, count in (("2_head_mri_t2", 94), ("3_head_ct_mridir", 409)):
                    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
                    page.set_default_timeout(60000)
                    try:
                        exercise(page, url, fixture, count, args.capture_dir, args.lossy, args.mask)
                    finally:
                        page.close()
            finally:
                browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("Browser test server is still running")


if __name__ == "__main__":
    main()
