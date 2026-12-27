"""Exercise the packaged browser's Part 10 export boundary on synthetic MR studies."""

from io import BytesIO
from struct import pack_into
from zipfile import ZipFile

from pydicom import dcmread
from pydicom.filebase import DicomBytesIO
from pydicom.filewriter import write_dataset


def native_dataset(dataset):
    wire = DicomBytesIO()
    wire.is_little_endian = True
    wire.is_implicit_VR = False
    write_dataset(wire, dataset)
    return wire.getvalue()


def verify_export_framing(case, page, url, root, study):
    original, second = root / "original", root / "second"
    original.mkdir()
    second.mkdir()
    files = study(original, 1, None)
    sources = [dcmread(path) for path in files]
    for path, source in zip(files, sources, strict=True):
        source.StudyDescription = "Synthetic study"
        source.DerivationDescription = "Synthetic derivation"
        source.ScheduledProcedureStepDescription = "Synthetic step"
        source.save_as(path, enforce_file_format=True)
    downloads = []
    record = downloads.append
    page.on("download", record)

    def menu(row):
        page.mouse.click(300, 15)  # Anonymize
        if row is None:
            page.mouse.click(320, 72)  # Open exported copy
            return
        page.mouse.click(320, 100)  # Advanced
        page.mouse.click(320, 44 + 28 * row)

    def check_metadata(copy):
        # PS3.15 2026e E.1-1 / E.1-1a. X requires absence, Z permits a dummy.
        for key in ("StudyDescription", "SeriesDescription", "DerivationDescription",
                    "ScheduledProcedureStepDescription"):
            case.assertNotIn(key, copy)
        case.assertEqual(copy["PatientName"].VR, "PN")
        case.assertEqual(str(copy.PatientName), "ANONYMOUS")
        case.assertEqual(copy.PatientID, "ANON001")

    def success(profile, series):
        with page.expect_download() as event:
            menu((2 if series else 0) + int(profile == "Strict"))
        case.assertTrue(case.after_paint(page)["exportAvailable"])
        case.assertEqual(event.value.suggested_filename, f"AsterSlice-{profile}.zip")
        with ZipFile(event.value.path()) as archive:
            case.assertEqual(archive.namelist(), [f"{i:06}.dcm" for i in range(1, 4)])
            for source, name in zip(sources, archive.namelist(), strict=True):
                copy = dcmread(BytesIO(archive.read(name)))
                case.assertEqual(copy.preamble, bytes(128))
                check_metadata(copy)
                case.assertNotEqual(copy.SOPInstanceUID, source.SOPInstanceUID)
                case.assertEqual(copy.PixelData, source.PixelData)

    def rejected(row):
        before = len(downloads)
        menu(row)
        state = case.after_paint(page)
        case.assertEqual((state["exportAvailable"], len(downloads) - before), (False, 0))

    def masking():
        # A high-contrast "HID" stamp on the middle slice only. The source
        # denies burned-in annotation. Check every stored sample in both ZIPs.
        stamp = ["#.#.###.##.", "#.#..#..#.#", "###..#..#.#", "#.#..#..#.#", "#.#.###.##."]
        source = sources[1]
        pixels = bytearray(source.PixelData)
        for y, line in enumerate(stamp, 31):
            for x, mark in enumerate(line, 9):
                if mark == "#":
                    pack_into("<H", pixels, 2 * (80 * y + x), 65535)
        source.PixelData = bytes(pixels)
        source.BurnedInAnnotation = "NO"
        source.save_as(files[1], enforce_file_format=True)
        expected = bytearray(pixels)
        for y in range(29, 38):
            expected[2 * (80 * y + 7):2 * (80 * y + 22)] = bytes(30)
        state = case.load_study(page, url, files)
        case.assertFalse(state["maskBurnedText"])
        menu(5)
        case.assertTrue(case.after_paint(page)["maskBurnedText"])
        for row, profile in [(0, "Basic"), (3, "Strict")]:
            with page.expect_download() as event:
                menu(row)
            case.assertEqual(event.value.suggested_filename, f"AsterSlice-{profile}-Masked-Review.zip")
            with ZipFile(event.value.path()) as archive:
                case.assertEqual(len(archive.namelist()), 3)
                for i, name in enumerate(sorted(archive.namelist())):
                    copy = dcmread(BytesIO(archive.read(name)))
                    case.assertEqual(copy.PixelData, expected if i == 1 else sources[i].PixelData)
                    check_metadata(copy)
        # Review zero-candidate frames too. Cancel once after the first
        # edit, then verify exactly which approved pixels survive in the ZIP.
        menu(6)
        case.assertTrue(case.after_paint(page)["reviewMasks"])
        before = len(downloads)
        for cancel in (True, False):
            menu(0)
            state = case.after_paint(page)
            case.assertEqual(state["reviewFrame"], 1)
            case.assertFalse(state["exportAvailable"])
            page.mouse.move(720, 455)
            page.mouse.down()
            page.mouse.move(740, 475)
            page.mouse.up()
            page.keyboard.press("Enter")
            case.assertEqual(case.after_paint(page)["reviewFrame"], 2)
            if cancel:
                page.keyboard.press("Escape")
                case.assertIsNone(case.after_paint(page)["reviewFrame"])
                case.assertEqual(len(downloads), before)
                continue
            page.mouse.click(465, 387)
            page.keyboard.press("Enter")
            case.assertEqual(case.after_paint(page)["reviewFrame"], 3)
            case.assertEqual(len(downloads), before)
            with page.expect_download() as event:
                page.keyboard.press("Enter")
            edited = bytearray(sources[0].PixelData)
            for y in range(40, 43):
                edited[2 * (80*y + 40):2 * (80*y + 43)] = bytes(6)
            with ZipFile(event.value.path()) as archive:
                case.assertEqual(len(archive.namelist()), 3)
                for i, name in enumerate(sorted(archive.namelist())):
                    copy = dcmread(BytesIO(archive.read(name)))
                    case.assertEqual(copy.PixelData, edited if i == 0 else sources[i].PixelData)
        menu(5)
        state = case.after_paint(page)
        case.assertFalse(state["maskBurnedText"])
        case.assertFalse(state["exportAvailable"])
        success("Strict", series=True)

    try:
        masking()
        # DICM at offset zero already passes the strict parser. Both forms
        # retain the source file meta required for a verified export.
        case.load_study(page, url, files)
        success("Basic", series=False)
        success("Strict", series=False)
        for path in files:
            path.write_bytes(path.read_bytes()[128:])
        case.load_study(page, url, files)
        success("Strict", series=False)

        # The active series is exportable on its own. A native member of a
        # different series blocks the study and invalidates the prior copy.
        others = [path.rename(second / f"other-{path.name}") for path in study(second, 2, None)]
        for path in others:
            path.write_bytes(native_dataset(dcmread(path)))
        state = case.load_study(page, url, files + others)
        case.assertEqual((state["series"], state["activeSeries"]), (2, 0))
        for row, profile in enumerate(("Basic", "Strict")):
            with case.subTest(mixed_study=profile):
                success(profile, series=True)
                rejected(row)
                menu(None)  # Open exported copy must not resurrect the single-series ZIP.
                case.assertEqual(case.after_paint(page)["series"], 2)

        # The first spatial slice is still framed. Every member must qualify.
        files[1].write_bytes(native_dataset(sources[1]))
        for kind, selected in (("mixed", files), ("native", others)):
            with case.subTest(series=kind):
                case.load_study(page, url, selected)
                rejected(3)  # Active series, Strict
    finally:
        page.remove_listener("download", record)
