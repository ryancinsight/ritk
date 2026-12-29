"""Download, verify and retain nine spatially overlapping classic PET/CT planes per study.

Muzi P, Wanner M, & Kinahan P. (2015). Data From RIDER Lung PET-CT.
The Cancer Imaging Archive. https://doi.org/10.7937/k9/tcia.2015.ofip7tvm
CC BY 3.0 https://creativecommons.org/licenses/by/3.0/
Gatidis, S., Kuestner, T. (2022). A whole-body FDG-PET/CT dataset with manually
annotated tumor lesions (FDG-PET-CT-Lesions) (Version 2) [dataset]. The Cancer
Imaging Archive. https://doi.org/10.7937/gkr0-xv29
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Use only public deidentified data in accordance with TCIA data usage policies.
Source bytes are unchanged. Only selection, order and file names differ.
Requires Python 3.10+, pydicom 3.0.2 and curl. No credentials required.
"""

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

from pydicom import dcmread

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"
# Reproducible identity = source series + ordinal in ascending axial z + SHA-256
# of concatenated, unmodified DICOM Part 10 files in that order.
# For gated PET sort by increasing Trigger Time within each axial plane.
SERIES = {
    ("rider-gate-match", "PT"): (
        "1.3.6.1.4.1.9328.50.17.103698278090000421494974069725958117654", 17 * 10,
        "38e14827ff3da8587e1f2a429229831e785e0edbcc5cd053303834616c57335e",
    ),
    ("rider-gate-match", "CT"): (
        "1.3.6.1.4.1.9328.50.17.322355996027645905047546073785682261761", 27,
        "bef71732972b965e85650725bc257e276d1aa68ea5813c01ec8e4c029d2060f6",
    ),
    ("rider-gated", "PT"): (
        "1.3.6.1.4.1.9328.50.17.12893784853819307182854144536562408646", 20 * 16,
        "6af7a979ea0821fced5e9449b693af7238e3517d034a9b4c50345ee89b5bb1db",
    ),
    ("rider-gated", "CT"): (
        "1.3.6.1.4.1.9328.50.17.239128004989837416416945732602366912494", 29,
        "94f53936b0cf634b2f2aef9401b17ba3adb4d4087495c39f5d5126e4d5d07ec4",
    ),
    ("fdg", "PT"): (
        "1.3.6.1.4.1.14519.5.2.1.203821609049986345658095992384146714714", 95,
        "aced12584a2d35c8f50b007c6a2da8378cb09e4f89417895574b639e599dcfde",
    ),
    ("fdg", "CT"): (
        "1.3.6.1.4.1.14519.5.2.1.65322111699534605769366388164900097790", 115,
        "3a54b8c5d32f5c54088bcc9e1f970dc43ba5bd83fc44d8f79d8e1cc96310b22e",
    ),
    ("rider-a", "PT"): (
        "1.3.6.1.4.1.9328.50.17.291571821487515984548641849413741819725", 48,
        "cbb450a2732245d77a8f073d9a8c7e8f4319f7866cd8c5f615d8352b3d9b7894",
    ),
    ("rider-a", "CT"): (
        "1.3.6.1.4.1.9328.50.17.14757585186102873266018054839066946934", 48,
        "fe73e6a1b25232c821fb29e7da4d84eacefe3f7ff75368925629ee8d0d59bbaf",
    ),
    ("rider-c", "PT"): (
        "1.3.6.1.4.1.9328.50.17.10308613002188064065304746188291350954", 143,
        "8f020c4c56e8e4c4f712257bf28dc1ab42ec583724735572e042c1960b31f00c",
    ),
    ("rider-c", "CT"): (
        "1.3.6.1.4.1.9328.50.17.129400330285968702160750070296285981529", 143,
        "bbb59a4bd8b7e1ad834096dd19a5127ae68e27d00232969aeef7a077e7402cb5",
    ),
}


STUDIES = tuple(study for study, modality in SERIES if modality == "PT")


def count(study, modality):
    slots = {"rider-gated": 16, "rider-gate-match": 10}
    return 9 * slots.get(study, 1) if modality == "PT" else 9


def verified_series(study, modality, planes):
    uid, _, digest = SERIES[study, modality]
    if len(planes) != count(study, modality) or hashlib.sha256(b"".join(planes)).hexdigest() != digest:
        raise ValueError(f"Unexpected TCIA source bytes for {study} {modality}")
    images = [dcmread(io.BytesIO(plane)) for plane in planes]
    if any(s.SeriesInstanceUID != uid or s.Modality != modality for s in images):
        raise ValueError(f"Unexpected series for {study} {modality}")
    return images


def load_series(root, study, modality):
    folder = root / study / modality
    planes = [(folder / f"{i:02}.dcm").read_bytes() for i in range(count(study, modality))]
    return verified_series(study, modality, planes)


def fetch(root, study, modality):
    uid, start, _ = SERIES[study, modality]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "series.zip"
        subprocess.run([
            "curl", "-fsSL", "--retry", "2", "--max-time", "160",
            f"{API}?SeriesInstanceUID={uid}", "-o", str(path),
        ], check=True, timeout=500)
        with ZipFile(path) as archive:
            license_name = b"CC BY 4.0" if study == "fdg" else b"CC BY 3.0"
            if license_name not in archive.read("LICENSE"):
                raise ValueError("Unexpected TCIA license")
            axial = []
            for member in archive.infolist():
                if member.filename.lower().endswith(".dcm"):
                    with archive.open(member) as fp:
                        image = dcmread(fp, specific_tags=["ImagePositionPatient", "TriggerTime"],
                                        stop_before_pixels=True)
                    order = (float(image.ImagePositionPatient[2]), float(image.get("TriggerTime", 0)))
                    axial.append((order, member))
            axial.sort(key=lambda pair: pair[0])
            planes = [archive.read(m) for _, m in axial[start:start + count(study, modality)]]
    verified_series(study, modality, planes)
    output = root / study / modality
    output.mkdir(parents=True, exist_ok=True)
    for i, plane in enumerate(planes):
        destination = output / f"{i:02}.dcm"
        if not destination.is_file() or destination.read_bytes() != plane:
            with destination.open("xb") as fp:
                fp.write(plane)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local directory for verified inputs")
    args = parser.parse_args()
    for key, kind in SERIES:
        fetch(args.source, key, kind)
