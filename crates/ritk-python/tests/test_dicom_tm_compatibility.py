"""Independent Part 10 authoring and GDCM-backed reading of TM repair.

No patient files or viewer-specific normalization are used as the oracle.
These checks qualify scalar-volume interoperability, not an entire IOD or
the RadiAnt / Slicer application UI.
"""

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
from pydicom.valuerep import validate_value

from ritk.io import read_image


ROOT = Path(__file__).resolve().parents[3]
SERIES = "2.25.1234567"
SAMPLES = np.arange(12, dtype=np.uint16).reshape(3, 2, 2) + 100


def _write_slice(path, index, samples):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = f"2.25.{1234600 + index}"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, preamble=bytes(128), file_meta=meta)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = "2.25.1234568"
    ds.SeriesInstanceUID = SERIES
    ds.FrameOfReferenceUID = "2.25.1234569"
    ds.PatientName = "Synthetic^Fixture"
    ds.PatientID = "SYNTHETIC"
    ds.StudyDate = "20260101"
    ds.StudyTime = "102030"
    ds.ContentTime = "120000"
    ds.InstanceNumber = index + 1
    ds.Modality = "CT"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, 2 * index]
    ds.PixelSpacing = [0.5, 0.75]
    ds.SliceThickness = 2
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.PixelData = samples.astype("<u2").tobytes()
    ds.save_as(path, enforce_file_format=True)


def _tm_element(element, text):
    raw = text.encode("ascii")
    raw += b" " * (len(raw) % 2)
    return struct.pack("<HH2sH", 8, element, b"TM", len(raw)) + raw


def _replace_tm(path, element, old, new):
    # Inject malformed wire text after an independent conformant write, without
    # relying on pydicom's invalid-value construction or warning policy.
    source = path.read_bytes()
    needle = _tm_element(element, old)
    assert source.count(needle) == 1
    path.write_bytes(source.replace(needle, _tm_element(element, new), 1))


def _read_gdcm(folder):
    reader = sitk.ImageSeriesReader()
    reader.SetImageIO("GDCMImageIO")
    names = reader.GetGDCMSeriesFileNames(str(folder), SERIES)
    assert len(names) == 3
    reader.SetFileNames(names)
    image = reader.Execute()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), SAMPLES)
    np.testing.assert_allclose(image.GetSpacing(), (0.75, 0.5, 2.0))
    np.testing.assert_allclose(image.GetOrigin(), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(image.GetDirection(), np.eye(3).ravel())


def _read_ritk(folder):
    image = read_image(str(folder), series_instance_uid=SERIES)
    assert image.shape == (3, 2, 2)
    np.testing.assert_array_equal(image.to_numpy(), SAMPLES)
    np.testing.assert_allclose(image.spacing, (2.0, 0.5, 0.75))
    np.testing.assert_allclose(image.origin, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(image.direction, np.eye(3).ravel())


def test_repaired_tm_series_is_readable_without_changing_acquired_planes(tmp_path):
    source, repaired = tmp_path / "source", tmp_path / "repaired"
    source.mkdir()
    cases = [
        ("z.dcm", "12:00:00.5", "120000.5"),
        ("m.dcm", "1:2:3.", "010203"),
        ("a.dcm", "120001.1234560", "120001.123456"),
    ]
    original = {}
    for index, (name, raw, _) in enumerate(cases):
        path = source / name
        _write_slice(path, index, SAMPLES[index])
        _replace_tm(path, 0x0033, "120000", raw)
        original[name] = path.read_bytes()

    # The original nonstandard spelling must not prevent spatial image import.
    _read_ritk(source)
    _read_gdcm(source)

    # Compile outside the test's runtime budget. CI builds this executable
    # once after the wheel; local runs can use the default release target.
    name = "repair_dicom_study.exe" if os.name == "nt" else "repair_dicom_study"
    default = ROOT / "target" / "release" / "examples" / name
    executable = Path(os.environ.get("RITK_REPAIR_STUDY_BIN", default)).resolve()
    assert executable.is_file(), (
        "Build the repair fixture executable before pytest: "
        "cargo build --locked --release -p ritk-io --example repair_dicom_study"
    )
    result = subprocess.run(
        [str(executable), str(source), str(repaired)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "instances=3 repaired=3 rewritten_times=3 unresolved_times=0" in result.stdout
    assert "unresolved_dates=0 unresolved_uids=0 unresolved_nontext=0" in result.stdout
    _read_ritk(repaired)
    _read_gdcm(repaired)

    for index, (name, _, expected) in enumerate(cases):
        assert (source / name).read_bytes() == original[name]
        decoded = pydicom.dcmread(repaired / name)
        assert decoded.ContentTime == expected
        validate_value("TM", str(decoded.ContentTime), pydicom.config.RAISE)
        assert decoded.SOPInstanceUID == f"2.25.{1234600 + index}"
        assert decoded.SeriesInstanceUID == SERIES
        assert list(decoded.ImagePositionPatient) == [0, 0, 2 * index]
        assert decoded.PixelData == SAMPLES[index].astype("<u2").tobytes()
        np.testing.assert_array_equal(decoded.pixel_array, SAMPLES[index])
