"""Repeat the desktop manual's CT anonymization exercise on the public MRI-DIR phantom."""

import json
import sys
import tempfile
from pathlib import Path

from pydicom import dcmread
from pydicom.datadict import tag_for_keyword
from viewer import Viewer, require

CT = Path(__file__).resolve().parents[2] / "test_data/3_head_ct_mridir/DICOM"
DESCRIPTIONS = {
    tag_for_keyword(name)
    for name in (
        "StudyDescription",
        "SeriesDescription",
        "DerivationDescription",
        "ScheduledProcedureStepDescription",
    )
}


def instance_files(folder):
    files = {}
    for path in folder.rglob("*.dcm"):
        number = int(dcmread(path, specific_tags=["InstanceNumber"]).InstanceNumber)
        require(number not in files, "duplicate CT instance number")
        files[number] = path
    require(len(files) == 409, "expected all 409 public CT instances")
    return files


def verify_copy(profile, folder):
    """Inspect every file with an independent reader, including private elements in items."""
    source, exported = instance_files(CT), instance_files(folder)
    require(source.keys() == exported.keys(), "instance membership changed")
    studies, series, instances, originals = set(), set(), set(), set()
    private = 0
    strict = profile == "Strict"
    for number in sorted(source):
        old, copy = dcmread(source[number]), dcmread(exported[number])
        require(old.PixelData == copy.PixelData, "pixel payload changed")
        private += sum(e.tag.is_private for e in old.iterall())
        require(
            not any(e.tag.is_private for e in copy.iterall()),
            "private element retained",
        )
        require(
            copy.PatientID == "ANON001" and str(copy.PatientName) == "ANONYMOUS",
            "unexpected patient fields",
        )
        require(
            old.PatientID != copy.PatientID and old.PatientName != copy.PatientName,
            "original patient field persisted",
        )
        require(
            old.get("StudyDate") and old.get("StudyDescription"),
            "expected populated original metadata",
        )
        if strict:
            require(not copy.get("StudyDate"), "strict copy still contains StudyDate")
        else:
            require(old.StudyDate == copy.get("StudyDate"), "basic copy changed StudyDate")
        require(
            not any(e.tag in DESCRIPTIONS for e in copy.iterall()),
            "description retained in " + profile + " copy",
        )
        studies.add(copy.StudyInstanceUID)
        series.add(copy.SeriesInstanceUID)
        instances.add(copy.SOPInstanceUID)
        originals.update(
            [old.StudyInstanceUID, old.SeriesInstanceUID, old.SOPInstanceUID]
        )
        require(
            copy.SOPInstanceUID == copy.file_meta.MediaStorageSOPInstanceUID,
            "SOP instance UID mismatch",
        )
    require(private == 42945, "unexpected source private element count")
    require(
        len(studies) == len(series) == 1 and len(instances) == len(source),
        "incorrect output UID relationships",
    )
    renewed = studies | series | instances
    require(
        len(renewed) == 411
        and renewed.isdisjoint(originals)
        and all(uid.is_valid for uid in renewed),
        "expected distinct replacement UIDs",
    )
    return {
        "profile": profile,
        "matching_payloads": len(exported),
        "removed_private_elements": private,
        "renewed_uids": len(renewed),
    }


def loaded_frame(frame):
    # SetWindowPos changes the client size before the first full repaint.
    # At 1004 x 704 the first plane starts at (276, 78). Check both chrome
    # borders as well as the selected series before comparing image pixels.
    return (
        frame.getpixel((84, 220)) == (38, 87, 112)
        and frame.getpixel((275, 80)) == (71, 81, 92)
        and frame.getpixel((276, 77)) == (79, 88, 98)
    )


def rendered_planes(frame):
    # At 1004 x 704 the three planes begin at x=276 + 244*i. Stay inside
    # the image and below the metadata. Retain the original RGB bytes.
    return tuple(
        frame.crop((332 + x, 315, 460 + x, 418)).tobytes() for x in (0, 244, 488)
    )


def export(pid, folder, profile, evidence):
    viewer = Viewer(pid, evidence)
    try:
        before = viewer.frame("loaded CT", loaded_frame)
        original = rendered_planes(before)
        require(all(min(p) < max(p) for p in original), "missing visible CT detail")
        before.save(evidence / "source.png")

        def menu():
            viewer.click(356, 14)
            return viewer.frame(
                "Anonymize menu",
                lambda f: (
                    f.getpixel((267, 15)) == (32, 105, 145)
                    and f.getpixel((268, 70)) == (56, 63, 72)
                ),
            )

        menu().save(evidence / "menu.png")
        viewer.click(356, 100)  # Advanced
        viewer.click(356, {"Basic": 44, "Strict": 72}[profile])
        viewer.choose_folder(folder, profile, 267)
        ready = viewer.frame(
            "export result",
            lambda f: (
                f.getpixel((267, 15)) == (35, 40, 47)
                and len(list(folder.rglob("*.dcm"))) == 409
            ),
        )
        ready.save(evidence / "report.png")
        menu()
        viewer.click(356, 72)  # Anonymize > Open exported copy
        badge = (18, 137, 190, 151)
        reopened = viewer.frame(
            "reopened CT",
            lambda f: (
                loaded_frame(f)
                and f.getpixel((267, 15)) == (35, 40, 47)
                and f.crop(badge).tobytes() != before.crop(badge).tobytes()
                and rendered_planes(f) == original
            ),
        )
        reopened.save(evidence / "reopened.png")
        viewer.record("reopened")
        viewer.close()
    except Exception:
        if viewer.last is not None:
            viewer.last.save(evidence / "last-client.png")
        raise


def verify(exe, evidence):
    from viewer import launch

    for profile in ("Basic", "Strict"):
        output = evidence / profile
        output.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / profile
            folder.mkdir()
            launch(exe, export, (folder, profile, output), paths=(CT,))
            result = verify_copy(profile, folder)
            (output / "verified.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
