"""Verify the real Anonymize menu against a public phantom and independent Part 10 reader."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from pydicom import dcmread
from pydicom.dataset import Dataset


def verify_study_copy(case, page, url, root, fixture):
    folder = Path(__file__).resolve().parents[1] / "test_data" / fixture / "DICOM"
    paths = []
    for i in range(1, 4):
        source = dcmread(folder / f"{i:08}.dcm")
        source.PatientID = "LOCAL-ONLY"
        source.PatientName = "Example^Local"
        source.PatientAddress = "Synthetic address"
        source.PatientBirthDate = "20000229"
        source.PatientSex = "F"
        source.PatientAge = "032Y"
        source.PatientTelephoneNumbers = "5550100"
        source.ReferringPhysicianName = "Example^Referrer"
        source.StudyDescription = "LOCAL-ONLY"
        source.SeriesDescription = "Example"
        source.ImageComments = "Local"
        # Optional procedure codes may duplicate free-text descriptions.
        local_code = Dataset()
        local_code.CodeValue = "SUPP"
        local_code.CodingSchemeDesignator = "99LOCAL"
        local_code.CodeMeaning = "Supplemental procedure detail"
        source.ProcedureCodeSequence = [local_code]
        source.RequestedProcedureCodeSequence = [local_code]
        source.ScheduledProtocolCodeSequence = [local_code]
        source.LongitudinalTemporalInformationModified = "UNMODIFIED"
        source.StudyDate = "20240229"
        source.StudyTime = "132105.007"
        source.add_new(0x00111010, "LO", "Private")
        if i == 2:
            for element, vr, value in [
                (0x10, "US", 512), (0x11, "US", 512), (0x15, "IS", "0"),
                (0x22, "LO", "LOCAL-ONLY"), (0x100, "US", 1), (0x102, "US", 0),
            ]:
                source.add_new(0x60000000 + element, vr, value)
        path = root / f"LOCAL-ONLY-{i}.dcm"
        source.save_as(path, enforce_file_format=True)
        if i == 2:
            # Corrupt exactly one default-repertoire byte, keeping the full
            # element framing and all source pixels available to the reader.
            raw = dcmread(path).get_item(0x00101010, keep_deferred=True)
            case.assertEqual(raw.value, b"032Y")
            encoded = bytearray(path.read_bytes())
            encoded[raw.value_tell] = 0xFF
            path.write_bytes(encoded)
        paths.append(path)

    def menu(row):
        page.mouse.click(300, 15)
        page.mouse.click(320, 44 + 28 * row)
        case.after_paint(page)

    case.load_study(page, url, paths)
    downloads = []
    record = downloads.append
    page.on("download", record)
    try:
        menu(0)
        page.keyboard.type("S2-99-01")
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        page.keyboard.press("Escape")
        case.assertFalse(downloads)
        menu(0)
        page.keyboard.type("S2-99-017XS2-99-017")
        page.keyboard.press("Enter")
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        case.assertFalse(downloads)
        page.keyboard.press("Escape")
        menu(0)
        page.keyboard.type("S2-99-018")
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        page.keyboard.press("Backspace")
        page.keyboard.type("7")
        page.keyboard.press("Enter")  # Review before committing.
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        with page.expect_download() as event:
            page.keyboard.press("Enter")
        case.assertEqual(event.value.suggested_filename, "AsterSlice-Coded.zip")
        case.assertTrue(case.after_paint(page)["exportAvailable"])
        with ZipFile(event.value.path()) as archive:
            case.assertEqual(archive.namelist(), [f"{i:06}.dcm" for i in range(1, 4)])
            studies, series, instances = set(), set(), set()
            for path, name in zip(paths, archive.namelist(), strict=True):
                a, b = dcmread(path), dcmread(BytesIO(archive.read(name)))
                case.assertNotIn("LongitudinalTemporalInformationModified", b)
                case.assertEqual(a.PatientID, "LOCAL-ONLY")
                case.assertEqual(str(b.PatientName), "S2-99-017")
                case.assertEqual(b.PatientID, "S2-99-017")
                for key in ("PatientBirthDate", "PatientSex", "ReferringPhysicianName",
                            "AccessionNumber", "StudyID"):
                    case.assertIn(key, b)
                    case.assertFalse(b.get(key))
                for key in ("PatientAge", "PatientAddress", "PatientTelephoneNumbers", "StudyDescription",
                            "SeriesDescription", "ImageComments", "PatientIdentityRemoved",
                            "ProcedureCodeSequence", "RequestedProcedureCodeSequence",
                            "ScheduledProtocolCodeSequence"):
                    case.assertNotIn(key, b)
                case.assertFalse(any(e.tag.is_private or e.tag.group == 0x6000 for e in b.iterall()))
                for key in ("FileMetaInformationVersion", "MediaStorageSOPClassUID", "TransferSyntaxUID"):
                    case.assertEqual(a.file_meta[key].value, b.file_meta[key].value)
                case.assertEqual(b.file_meta.MediaStorageSOPInstanceUID, b.SOPInstanceUID)
                case.assertEqual(b.file_meta.MediaStorageSOPClassUID, b.SOPClassUID)
                for key in ("SpecificCharacterSet", "ImageType", "SOPClassUID", "StudyDate",
                            "StudyTime", "Modality", "SeriesNumber", "InstanceNumber",
                            "ImagePositionPatient", "ImageOrientationPatient", "SamplesPerPixel",
                            "PhotometricInterpretation", "Rows", "Columns", "PixelSpacing",
                            "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
                            "WindowCenter", "WindowWidth", "RescaleIntercept", "RescaleSlope", "PixelData"):
                    case.assertEqual(key in a, key in b, key)
                    if key in a:
                        case.assertEqual(a[key].value, b[key].value, key)
                for key, group in (("StudyInstanceUID", studies), ("SeriesInstanceUID", series),
                                   ("SOPInstanceUID", instances)):
                    case.assertNotEqual(a[key].value, b[key].value)
                    group.add(b[key].value)
            case.assertEqual((len(studies), len(series), len(instances)), (1, 1, 3))
        page.keyboard.press("Escape")
        menu(1)
        case.assertTrue(case.after_paint(page)["loaded"])
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        damaged = dcmread(paths[-1])
        del damaged.StudyTime
        damaged.save_as(paths[-1], enforce_file_format=True)
        case.load_study(page, url, paths)
        menu(0)
        page.keyboard.type("S2-99-017")
        page.keyboard.press("Enter")
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        case.assertEqual(len(downloads), 1)
        # Missing on every image is distinct from a partially missing clock.
        # Use fresh copies so the malformed age remains a separate regression.
        for path in paths:
            sample = dcmread(path)
            if "StudyTime" in sample:
                del sample.StudyTime
            if "PatientAge" in sample:
                del sample.PatientAge
            if fixture == "2_head_mri_t2":
                sample.StudyDate = ""
            sample.save_as(path, enforce_file_format=True)
        case.load_study(page, url, paths)
        menu(0)
        page.keyboard.type("S2-99-017")
        page.keyboard.press("Enter")
        with page.expect_download() as event:
            page.keyboard.press("Enter")
        case.assertEqual(event.value.suggested_filename, "AsterSlice-Coded-Check-Clock.zip")
        with ZipFile(event.value.path()) as archive:
            case.assertEqual(len(archive.namelist()), len(paths))
            for path, name in zip(paths, archive.namelist(), strict=True):
                a, b = dcmread(path), dcmread(BytesIO(archive.read(name)))
                case.assertNotIn("StudyTime", a)
                case.assertEqual(b.StudyTime, "000000")
                if fixture == "2_head_mri_t2":
                    case.assertFalse(a.StudyDate)
                    case.assertEqual(b.StudyDate, "19000101")
                else:
                    case.assertEqual(b.StudyDate, "20240229")
                case.assertEqual(b.LongitudinalTemporalInformationModified, "MODIFIED")
                case.assertEqual(a.PixelData, b.PixelData)
        page.keyboard.press("Escape")
        menu(1)
        case.assertTrue(case.after_paint(page)["loaded"])
        # Reopen the same incomplete-clock study with a signed "PAT" label
        # in the middle slice. Change the switch after confirming the code.
        source = dcmread(paths[1])
        source.BurnedInAnnotation = "NO"
        pixels = bytearray(source.PixelData)
        stamp = ["####...###..#####", "#...#.#...#...#..", "#...#.#...#...#..",
                 "####..#####...#..", "#.....#...#...#..", "#.....#...#...#..",
                 "#.....#...#...#.."]
        for y, row in enumerate(stamp, 6):
            for x, ink in enumerate(row, 8):
                if ink == "#":
                    offset = 2 * (512 * y + x)
                    pixels[offset:offset + 2] = (2500).to_bytes(2, "little")
        source.PixelData = bytes(pixels)
        source.save_as(paths[1], enforce_file_format=True)
        expected = bytearray(pixels)
        for y in range(4, 15):
            offset = 2 * (512 * y + 6)
            expected[offset:offset + 42] = b"\x00\x80" * 21
        case.assertFalse(case.load_study(page, url, paths)["maskBurnedText"])
        menu(0)
        page.keyboard.type("S2-99-017")
        page.keyboard.press("Enter")
        page.mouse.click(610, 506)
        case.assertTrue(case.after_paint(page)["maskBurnedText"])
        page.keyboard.press("Enter")
        case.assertFalse(case.after_paint(page)["exportAvailable"])
        with page.expect_download() as event:
            page.keyboard.press("Enter")
        case.assertEqual(event.value.suggested_filename, "AsterSlice-Coded-Masked-Review-Check-Clock.zip")
        with ZipFile(event.value.path()) as archive:
            for i, (path, name) in enumerate(zip(paths, archive.namelist(), strict=True)):
                copy = dcmread(BytesIO(archive.read(name)))
                case.assertEqual(copy.PatientID, "S2-99-017")
                case.assertEqual(copy.StudyTime, "000000")
                case.assertEqual(copy.PixelData, expected if i == 1 else dcmread(path).PixelData)
        case.assertEqual(dcmread(paths[1]).PixelData, pixels)
        page.keyboard.press("Escape")
        menu(1)
        case.assertTrue(case.after_paint(page)["loaded"])
        menu(0)
        page.keyboard.press("F2")
        case.assertFalse(case.after_paint(page)["maskBurnedText"])
        page.keyboard.press("Escape")
    finally:
        page.remove_listener("download", record)
