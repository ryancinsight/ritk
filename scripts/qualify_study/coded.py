"""Exercise the public CT and MR coded-copy instructions in the portable app."""

import json
import sys
import tempfile
from pathlib import Path

from manual import CT, loaded_frame, rendered_planes
from pydicom import dcmread
from viewer import SIZE, Viewer, launch, require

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


# Match the centered subject dialog and its switch in window_controls/subject.rs.
LEFT, TOP = (SIZE[0] - 520) // 2, (SIZE[1] - 282) // 2
ACCENT, PAPER = (109, 223, 210), (237, 243, 250)
PROMPT = (LEFT + 16, TOP + 240, LEFT + 504, TOP + 273)
TITLE = (LEFT + 16, TOP + 12, LEFT + 504, TOP + 43)


def dialog(frame):
    return frame.getpixel((SIZE[0] // 2, TOP + 1)) == ACCENT


def mask_state(frame, enabled):
    # The off knob moves right when enabled, revealing the colored track.
    return dialog(frame) and frame.getpixel((LEFT + 461, TOP + 196)) == (
        ACCENT if enabled else PAPER
    )


def confirmed(frame, entry, enabled):
    return (
        mask_state(frame, enabled)
        and frame.crop(PROMPT).tobytes() != entry.crop(PROMPT).tobytes()
    )


def finished(frame, review):
    return dialog(frame) and frame.crop(TITLE).tobytes() != review.crop(TITLE).tobytes()


def review_frames(viewer, evidence, count):
    import win32con as wc

    previous = None
    for number in range(1, count + 1):
        # Wait for Apply and a new frame counter. Consecutive slices may have
        # identical pixels. Never send another Enter for a stale repaint.
        frame = viewer.frame(
            f"review frame {number}",
            lambda f, previous=previous: (
                f.getpixel((SIZE[0] // 2 + 285, SIZE[1] - 26)) == (100, 227, 203)
                and f.crop((14, 10, 320, 32)).tobytes() != previous
            ),
        )
        previous = frame.crop((14, 10, 320, 32)).tobytes()
        if number in (1, count):
            frame.save(evidence / f"frame-{number}.png")
        viewer.key(wc.VK_RETURN)


def exercise(pid, destination, evidence, count, mode):
    import win32con as wc
    import win32gui as gui

    viewer = Viewer(pid, evidence)
    try:
        before = viewer.frame("source", loaded_frame)
        planes = rendered_planes(before)
        require(all(min(p) < max(p) for p in planes), "expected three visible planes")
        before.save(evidence / "source.png")

        def menu():
            viewer.click(356, 14)
            viewer.frame("menu", lambda f: f.getpixel((267, 15)) == (32, 105, 145))

        menu()
        viewer.click(356, 44)
        entry = viewer.frame("masking starts off", lambda f: mask_state(f, False))
        masking = mode != "off"
        if masking:
            viewer.key(wc.VK_F2)
            viewer.frame("masking enabled", lambda f: mask_state(f, True))
        if mode == "review":
            viewer.key(wc.VK_F3)
        for char in "S2-99-018":
            gui.PostMessage(viewer.hwnd, wc.WM_CHAR, ord(char), 1)
        viewer.key(wc.VK_BACK)
        gui.PostMessage(viewer.hwnd, wc.WM_CHAR, ord("7"), 1)
        viewer.key(wc.VK_RETURN)
        review = viewer.frame("review code", lambda f: confirmed(f, entry, masking))
        review.save(evidence / "review.png")
        require(not any(destination.iterdir()), "premature write")
        viewer.key(wc.VK_RETURN)
        viewer.choose_folder(destination, "coded", 267)
        if mode == "review":
            review_frames(viewer, evidence, count)
        result = viewer.frame(
            "export report",
            lambda f: (
                finished(f, review) and len(list(destination.rglob("*.dcm"))) == count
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
                loaded_frame(f)
                and f.crop(badge).tobytes() != before.crop(badge).tobytes()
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
        for mode in ("off", "automatic", "review"):
            evidence = folder / source.parent.name / mode
            evidence.mkdir(parents=True)
            with tempfile.TemporaryDirectory() as temp:
                destination = Path(temp) / "coded"
                destination.mkdir()
                args = (destination, evidence, count, mode)
                launch(exe, exercise, args, paths=(source,))
                checked = inspect(source, destination, count, private)
                (evidence / "verified.json").write_text(
                    json.dumps(checked, indent=2), encoding="utf-8"
                )


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
