"""Check the original CC BY 4.0 study at doi:10.5281/zenodo.3968290."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from pydicom import dcmread
from pydicom.valuerep import DT

ARCHIVE = "f72ba9c54e49c0aa73a1b957fcb9181ed4a9fec4d3522e8cd555b3654bdacc3c"
MEMBERS = {
    0: "bad3a7ee004654b14d73d8e6ed9c41849ac6acefbef15f58ce56d2fbcf9f1416",
    2: "a4a949fe7e41e75d2b9ce8efed4544b738b6ca0683168ffb37c9a9e0fc4ded98",
    3: "e1d20bbc736fb31ca499fad32ab7749bb6383e1e3eccd14c1863434d7c433608",
    4: "17304b764495596d4987109c3e6f1558af23e10fefc78db0b6765e4789a740af",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify_hash(path, expected):
    with path.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").hexdigest() == expected, "SHA-256 mismatch")


def extract(archive, member, path):
    with archive.open(archive.infolist()[member]) as src, path.open("xb") as dest:
        shutil.copyfileobj(src, dest)
    verify_hash(path, MEMBERS[member])
    return dcmread(path, stop_before_pixels=True)


def measurements(pet, ct, depth, delay):
    axis = [-1, 0, 0, 0, -1, 0]
    measures = pet.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
    require(
        ct.PixelSpacing == measures.PixelSpacing == [0.2, 0.2]
        and ct.SliceThickness == measures.SliceThickness == 0.2
        and ct.SpacingBetweenSlices == -0.2
        and ct.ImageOrientationPatient == axis
        and ct.ImagePositionPatient == [34.2, 34.2, depth / 10],
        "CT grid and pixel measures",
    )
    z = []
    require(
        pet.SOPClassUID == pet.file_meta.MediaStorageSOPClassUID == "1.2.840.10008.5.1.4.1.1.130",
        "expected Enhanced PET",
    )
    require(
        pet.Manufacturer == "PMOD Technologies" and pet.ImageType[0] == "DERIVED",
        "unexpected writer",
    )
    require(
        [(d.DimensionIndexPointer, d.FunctionalGroupPointer) for d in pet.DimensionIndexSequence]
        == [(0x00209057, 0x00209111), (0x00209128, 0x00209111)],
        "dimension ownership",
    )
    start = DT(pet.AcquisitionDateTime)
    injection = DT(pet.RadiopharmaceuticalInformationSequence[0].RadiopharmaceuticalStartDateTime)
    require(start - injection == timedelta(seconds=delay), "dose interval")
    require(not pet.get("SUVType") and pet.Units == "SUV", "unspecified SUV type")
    for index, frame in zip(range(1, depth + 1), pet.PerFrameFunctionalGroupsSequence, strict=True):
        position = frame.PlanePositionSequence[0].ImagePositionPatient
        require(
            position[:2] == [34.2, 34.2]
            and frame.PlaneOrientationSequence[0].ImageOrientationPatient == axis,
            "PET grid",
        )
        z.append(Decimal(str(position[2])))
        item = frame.FrameContentSequence[0]
        require(
            list(item.DimensionIndexValues) == [index, 1]
            and item.InStackPositionNumber == index
            and item.TemporalPositionIndex == 1,
            "dimension index",
        )
        require(
            DT(item.FrameAcquisitionDateTime) == start
            and item.FrameAcquisitionDuration == 1_832_000
            and DT(item.FrameReferenceDateTime) - start == timedelta(seconds=916),
            "frame reference",
        )
        code = frame.RealWorldValueMappingSequence[0].MeasurementUnitsCodeSequence[0]
        require(
            (code.CodingSchemeDesignator, code.CodeValue) == ("UCUM", "{SUV}"),
            "SUV units",
        )

    # Compare the exact maximum DS residual against the reversed nominal CT grid.
    residual = max(abs(value - Decimal(2 * i + 2 - depth) / 10) for i, value in enumerate(z))
    require(residual == Decimal("1e-12"), "PET plane coordinates")
    return median(np.diff(np.array(z, dtype=float)))


def display_digest(path):
    pet = dcmread(path)
    require(
        pet.PixelRepresentation == 1
        and pet.BitsStored == pet.BitsAllocated == 16
        and pet.HighBit == 15
        and pet.file_meta.TransferSyntaxUID.is_little_endian,
        "expected signed little-endian samples",
    )
    pixels = np.frombuffer(pet.PixelData, dtype="<i2").reshape(-1, pet.Rows, pet.Columns)
    digest = hashlib.sha256()
    for raw, frame in zip(pixels, pet.PerFrameFunctionalGroupsSequence, strict=True):
        transform = frame.PixelValueTransformationSequence[0]
        # Signed 16-bit samples are exactly representable in the display type.
        # Match each rounding, with a separate multiply and add in binary32.
        scaled = raw.astype(np.float32) * np.float32(transform.RescaleSlope)
        digest.update((scaled + np.float32(transform.RescaleIntercept)).astype("<f4", copy=False))
    return digest.hexdigest()


def command(binary, folder, first, second):
    return [
        binary,
        folder,
        "--metis-native",
        "--capture",
        folder.parent / "capture.png",
        "--series-instance-uid",
        first.SeriesInstanceUID,
        "--compare-series-instance-uid",
        second.SeriesInstanceUID,
        "--fusion",
    ]


def refuse(binary, folder, first, second, depth):
    result = subprocess.run(
        command(binary, folder, first, second),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    check_refusal(result, folder, first, depth)


def check_refusal(result, folder, first, depth):
    output = folder.parent / "capture.png"
    expected = (
        "Fusion requires source-qualified DICOM patient geometry"
        if depth == 1078
        else "Enhanced PET In-concatenation Total Number must exceed one, got 1"
    )
    # A secondary series failure carries the native comparison context.
    if depth == 1180 and first.Modality == "CT":
        expected = f"open the comparison DICOM series Caused by: {expected}"
    matches = " ".join(result.stderr.split()) == f"Error: {expected}"
    require(
        result.returncode == 1
        and not output.exists()
        and not result.stdout
        and matches,
        f"unexpected {first.Modality}-first refusal at {depth} frames "
        f"(exit={result.returncode}, capture={output.exists()}, "
        f"stdout={bool(result.stdout)}, diagnostic_match={matches})",
    )


def check(binary, probe, archive, depth, delay, pt_index, ct_index):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "study"
        folder.mkdir()
        first = folder / "a.dcm"
        second = folder / "b.dcm"
        pt = extract(archive, pt_index, first)
        ct = extract(archive, ct_index, second)
        require(
            pt.NumberOfFrames == ct.NumberOfFrames == depth
            and ct.SOPClassUID
            == ct.file_meta.MediaStorageSOPClassUID
            == "1.2.840.10008.5.1.4.1.1.2",
            "source objects",
        )
        require(
            pt.StudyInstanceUID != ct.StudyInstanceUID
            and pt.FrameOfReferenceUID
            and not ct.get("FrameOfReferenceUID"),
            "unproven alignment",
        )
        spacing = measurements(pt, ct, depth, delay)
        expected = (
            f"{spacing} {display_digest(first)}" if depth == 1078 else "invalid-concatenation"
        )
        if depth == 1180:
            require(
                pt.InConcatenationNumber == pt.InConcatenationTotalNumber == 1
                and pt.ConcatenationFrameOffsetNumber == 0,
                "single member declaration",
            )
        actual = subprocess.run(
            [probe, first], stdout=subprocess.PIPE, text=True, timeout=240, check=True
        )
        require(
            actual.stdout.strip() == expected,
            "reader differs from independent reference",
        )
        refuse(binary, folder, pt, ct, depth)
        first.rename(folder / "swap.dcm")
        second.rename(first)
        (folder / "swap.dcm").rename(second)
        refuse(binary, folder, ct, pt, depth)
        verify_hash(first, MEMBERS[ct_index])
        verify_hash(second, MEMBERS[pt_index])
        return {
            "frames": depth,
            "reader": expected,
            "dose_elapsed_s": delay,
            "desktop": (
                "Both orders refused fusion for unqualified patient geometry."
                if depth == 1078
                else "Both orders refused an invalid concatenation before fusion."
            ),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as data:
        require(hashlib.file_digest(data, "sha256").hexdigest() == ARCHIVE, "archive digest")
        data.seek(0)
        with ZipFile(data) as source:
            results = [
                check(args.binary.resolve(), args.probe.resolve(), source, *case)
                for case in [(1078, 2318, 0, 2), (1180, 8458, 3, 4)]
            ]
    print(json.dumps({"archive_sha256": ARCHIVE, "cases": results}, indent=2))
