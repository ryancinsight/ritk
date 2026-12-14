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
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.filebase import DicomBytesIO
from pydicom.filewriter import write_dataset
from pydicom.uid import CTImageStorage, ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian
from pydicom.valuerep import validate_value

from dicom_fixture_writer import write_part10_fixture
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
    write_part10_fixture(path, ds)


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


def _read_gdcm(folder, samples=SAMPLES):
    reader = sitk.ImageSeriesReader()
    reader.SetImageIO("GDCMImageIO")
    names = reader.GetGDCMSeriesFileNames(str(folder), SERIES)
    assert len(names) == 3
    reader.SetFileNames(names)
    image = reader.Execute()
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), samples)
    np.testing.assert_allclose(image.GetSpacing(), (0.75, 0.5, 2.0))
    np.testing.assert_allclose(image.GetOrigin(), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(image.GetDirection(), np.eye(3).ravel())


def _read_ritk(folder, samples=SAMPLES):
    image = read_image(str(folder), series_instance_uid=SERIES)
    assert image.shape == (3, 2, 2)
    np.testing.assert_array_equal(image.to_numpy(), samples)
    np.testing.assert_allclose(image.spacing, (2.0, 0.5, 0.75))
    np.testing.assert_allclose(image.origin, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(image.direction, np.eye(3).ravel())


def _run_repair(source, repaired, *flags):
    # Compile outside the test's runtime budget. CI builds this executable
    # once after the wheel; local runs can use the default release target.
    name = "repair_dicom_study.exe" if os.name == "nt" else "repair_dicom_study"
    default = ROOT / "target" / "release" / "examples" / name
    executable = Path(os.environ.get("RITK_REPAIR_STUDY_BIN", default)).resolve()
    assert executable.is_file(), (
        "Build the repair fixture executable before pytest: "
        "cargo build --locked --release -p ritk-io --example repair_dicom_study"
    )
    return subprocess.run(
        [str(executable), str(source), str(repaired), *flags],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )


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

    result = _run_repair(source, repaired)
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


@pytest.mark.parametrize(
    ("syntax", "implicit", "little"),
    [
        (ImplicitVRLittleEndian, True, True),
        (ExplicitVRLittleEndian, False, True),
        (ExplicitVRBigEndian, False, False),
    ],
)
def test_headerless_study_recovery_preserves_signed_pixels_and_geometry(
    tmp_path, syntax, implicit, little
):
    source = tmp_path / "source"
    repaired = tmp_path / "repaired"
    source.mkdir()
    samples = np.array(
        [-32768, -1000, -5, 0, -101, 1, 257, 4095, -42, 2, 1024, 32767],
        dtype=np.int16,
    ).reshape(3, 2, 2)
    order = "<" if little else ">"
    names = ["z.dcm", "m", "a.DICOM"]
    originals = {}
    for index, name in enumerate(names):
        path = source / name
        _write_slice(path, index, SAMPLES[index])
        ds = pydicom.dcmread(path)
        ds.PixelRepresentation = 1
        ds.PixelData = samples[index].astype(order + "i2").tobytes()
        ds["PixelData"].VR = "OW"
        reference = Dataset()
        reference.ReferencedSOPClassUID = CTImageStorage
        reference.ReferencedSOPInstanceUID = "2.25.1234699"
        ds.ReferencedImageSequence = [reference]
        stream = DicomBytesIO()
        stream.is_implicit_VR = implicit
        stream.is_little_endian = little
        write_dataset(stream, ds)
        raw = stream.getvalue()
        assert raw[128:132] != b"DICM"

        # Inject recoverable legacy text without relying on a writer's
        # normalization of invalid values.
        def tm(value):
            value = value.encode("ascii")
            value += b" " * (len(value) % 2)
            if implicit:
                return struct.pack(order + "HHI", 8, 0x0033, len(value)) + value
            return struct.pack(order + "HH2sH", 8, 0x0033, b"TM", len(value)) + value

        assert raw.count(tm("120000")) == 1
        raw = raw.replace(tm("120000"), tm("12:00:00.5"), 1)
        path.write_bytes(raw)
        originals[name] = raw

    (source / "notes.txt").write_bytes(b"not DICOM")
    (source / "empty.txt").write_bytes(b"")
    _read_ritk(source, samples)
    result = _run_repair(source, repaired, "--recover-native")
    assert "instances=3 repaired=3 rewritten_times=3 unresolved_times=0" in result.stdout
    assert "native_headers_recovered=3 non_dicom_skipped=2" in result.stdout
    assert not (repaired / "notes.txt").exists()
    assert not (repaired / "empty.txt").exists()

    for index, name in enumerate(names):
        assert (source / name).read_bytes() == originals[name]
        path = repaired / name
        assert path.read_bytes()[128:132] == b"DICM"
        decoded = pydicom.dcmread(path)
        assert decoded.file_meta.TransferSyntaxUID == syntax
        assert decoded.file_meta.MediaStorageSOPClassUID == CTImageStorage
        assert decoded.file_meta.MediaStorageSOPInstanceUID == decoded.SOPInstanceUID
        assert decoded.SOPInstanceUID == f"2.25.{1234600 + index}"
        assert decoded.SeriesInstanceUID == SERIES
        assert decoded.ContentTime == "120000.5"
        assert decoded.ReferencedImageSequence[0].ReferencedSOPInstanceUID == "2.25.1234699"
        assert decoded.PixelRepresentation == 1
        assert decoded.PixelData == samples[index].astype(order + "i2").tobytes()
        np.testing.assert_array_equal(decoded.pixel_array, samples[index])
        np.testing.assert_array_equal(decoded.ImagePositionPatient, [0, 0, 2 * index])
        np.testing.assert_allclose(decoded.PixelSpacing, [0.5, 0.75])
    _read_ritk(repaired, samples)
    _read_gdcm(repaired, samples)


def test_repair_cli_preserves_history_and_protected_bytes(tmp_path):
    source, copy = tmp_path / "source", tmp_path / "copy"
    source.mkdir()
    original = {}
    for i, name in enumerate(("a.dcm", "b.dcm", "c.dcm")):
        path = source / name
        _write_slice(path, i, SAMPLES[i])
        ds = pydicom.dcmread(path)
        if i == 0:
            old = Dataset()
            old.StudyTime = "072900"
            change = Dataset()
            change.ModifiedAttributesSequence = [old]
            ds.OriginalAttributesSequence = [change]
        else:
            # The marker requests preservation. The fixture makes no claim
            # about the validity of a cryptographic signature.
            item = Dataset()
            item.DigitalSignaturesSequence = [Dataset()]
            ds.ReferencedImageSequence = [item]
        if i == 2:
            stream = DicomBytesIO()
            stream.is_implicit_VR = False
            stream.is_little_endian = True
            write_dataset(stream, ds)
            path.write_bytes(stream.getvalue())
        else:
            write_part10_fixture(path, ds)
        _replace_tm(path, 0x0030, "102030", "10:20:30")
        if i == 0:
            _replace_tm(path, 0x0030, "072900", "07:29")
        original[name] = path.read_bytes()

    result = _run_repair(source, copy, "--recover-native")
    assert "instances=3 repaired=1 rewritten_times=1" in result.stdout
    assert "signed_instances_preserved=2 signed_native_instances_preserved=1" in result.stdout
    current = pydicom.dcmread(copy / "a.dcm")
    assert current.StudyTime == "102030"
    assert current.OriginalAttributesSequence[0].ModifiedAttributesSequence[0].StudyTime == "07:29"
    for name in ("b.dcm", "c.dcm"):
        assert (copy / name).read_bytes() == original[name]
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original


@pytest.mark.parametrize("bad", [bytes(128) + b"DICM", b"incomplete native dataset"])
def test_repair_cli_rolls_back_without_printing_source_identifiers(tmp_path, bad):
    source = tmp_path / "Smith_John_MRN12345"
    source.mkdir()
    _write_slice(source / "a.dcm", 0, SAMPLES[0])
    (source / "z-MRN998877.dcm").write_bytes(bad)
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    copy = tmp_path / "copy"
    with pytest.raises(subprocess.CalledProcessError) as captured:
        _run_repair(source, copy, "--recover-native")
    assert not list(copy.rglob("*"))
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    diagnostic = captured.value.stdout + captured.value.stderr
    assert "MRN" not in diagnostic and "Smith" not in diagnostic
    assert "DICOM" in diagnostic
