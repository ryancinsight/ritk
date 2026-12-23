"""Exercise the public CT and MR coded-copy instructions in the portable app."""

import json
import sys
import tempfile
from pathlib import Path

from manual import CT, rendered_planes
from pydicom import dcmread
from viewer import Viewer, launch, require

MR = CT.parents[1] / "2_head_mri_t2/DICOM"
CODE = "S2-99-017"


def files(root, count):
    ordered = {}
    for path in root.rglob("*.dcm"):
        i = int(dcmread(path, specific_tags=["InstanceNumber"]).InstanceNumber)
        require(i not in ordered, "duplicate instance number")
        ordered[i] = path
    require(len(ordered) == count, "image count changed")
    return ordered


def inspect(root, destination, count, private_count):
    source, result = files(root, count), files(destination, count)
    require(source.keys() == result.keys(), "study membership changed")
    studies, series, instances, originals = set(), set(), set(), set()
    private = 0
    for i, path in source.items():
        before, after = dcmread(path), dcmread(result[i])
        for key in (
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "Modality",
            "Rows",
            "Columns",
            "StudyDate",
            "StudyTime",
            "PixelData",
        ):
            require(before[key].value == after[key].value, f"changed {key}")
        for key in ("RescaleSlope", "RescaleIntercept", "WindowCenter", "WindowWidth"):
            require(before.get(key) == after.get(key), f"changed {key}")
        require(str(after.PatientName) == after.PatientID == CODE, "wrong code")
        require(before.PatientID != CODE, "source was already coded")
        private += sum(e.tag.is_private for e in before.iterall())
        require(not any(e.tag.is_private for e in after.iterall()), "private element")
        for key in ("PatientAge", "SeriesDescription", "StudyDescription"):
            require(key not in after, f"retained {key}")
        for key in ("PatientBirthDate", "PatientSex", "AccessionNumber", "StudyID"):
            require(key in after and not after.get(key), f"expected empty {key}")
        require(
            after.SOPInstanceUID == after.file_meta.MediaStorageSOPInstanceUID,
            "file and dataset instance differ",
        )
        studies.add(after.StudyInstanceUID)
        series.add(after.SeriesInstanceUID)
        instances.add(after.SOPInstanceUID)
        originals.update(
            (before.StudyInstanceUID, before.SeriesInstanceUID, before.SOPInstanceUID)
        )
    require(private == private_count, "source private tag count differs")
    renewed = studies | series | instances
    require(
        len(studies) == len(series) == 1 and len(instances) == count, "UID grouping"
    )
    require(
        len(renewed) == count + 2
        and renewed.isdisjoint(originals)
        and all(uid.is_valid for uid in renewed),
        "incorrect replacement UIDs",
    )
    return {
        "matching_payloads": count,
        "private_removed": private,
        "renewed_uids": len(renewed),
    }


def exercise(pid, destination, evidence, count):
    import win32con as wc
    import win32gui as gui

    viewer = Viewer(pid, evidence)
    try:
        before = viewer.frame(
            "source", lambda f: f.getpixel((84, 220)) == (38, 87, 112)
        )
        planes = rendered_planes(before)
        require(all(min(p) < max(p) for p in planes), "expected three visible planes")
        before.save(evidence / "source.png")

        def menu():
            viewer.click(356, 14)
            viewer.frame("menu", lambda f: f.getpixel((267, 15)) == (32, 105, 145))

        def dialog(f):
            return f.getpixel((502, 234)) == (109, 223, 210)

        menu()
        viewer.click(356, 44)
        entry = viewer.frame("subject code entry", dialog)
        for char in "S2-99-018":
            gui.PostMessage(viewer.hwnd, wc.WM_CHAR, ord(char), 1)
        viewer.key(wc.VK_BACK)
        gui.PostMessage(viewer.hwnd, wc.WM_CHAR, ord("7"), 1)
        viewer.key(wc.VK_RETURN)
        prompt = (260, 425, 740, 465)
        review = viewer.frame(
            "review code",
            lambda f: (
                dialog(f) and f.crop(prompt).tobytes() != entry.crop(prompt).tobytes()
            ),
        )
        review.save(evidence / "review.png")
        require(not any(destination.iterdir()), "premature write")
        viewer.key(wc.VK_RETURN)
        viewer.choose_folder(destination, "coded", 267)
        title = (260, 245, 740, 276)
        result = viewer.frame(
            "export report",
            lambda f: (
                dialog(f)
                and f.crop(title).tobytes() != review.crop(title).tobytes()
                and len(list(destination.rglob("*.dcm"))) == count
            ),
        )
        result.save(evidence / "report.png")
        viewer.key(wc.VK_ESCAPE)
        viewer.frame("dismiss report", lambda f: not dialog(f))
        menu()
        viewer.click(356, 72)
        badge = (18, 137, 190, 151)
        reopened = viewer.frame(
            "reopen coded study",
            lambda f: (
                f.crop(badge).tobytes() != before.crop(badge).tobytes()
                and rendered_planes(f) == planes
            ),
        )
        reopened.save(evidence / "reopened.png")
        viewer.record("reopened")
        viewer.close()
    except Exception:
        if viewer.last is not None:
            viewer.last.save(evidence / "last-client.png")
        raise


def verify(exe, folder):
    for source, count, private in ((CT, 409, 42945), (MR, 94, 15510)):
        evidence = folder / source.parent.name
        evidence.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "coded"
            destination.mkdir()
            launch(exe, exercise, (destination, evidence, count), paths=(source,))
            checked = inspect(source, destination, count, private)
            (evidence / "verified.json").write_text(
                json.dumps(checked, indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
