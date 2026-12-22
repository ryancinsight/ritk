"""Generate complete DICOM Part 10 series for the packaged Windows viewer.

A and B use one frame and parallel planes at z = 0..8 mm. With LINEAR
C=128, W=256, input [0,255] maps identically to the 8-bit display. A
central plateau codes each physical position. A border ramp keeps each
slice nonconstant. The long series supplies actual independent work for
observation between selection and completion, with no clock or I/O hooks.
"""

import io
import struct
from pathlib import Path

from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

DEPTH = 9
LEVELS = (32, 128)
STEP = 8
TAIL = 16384


def image(series, z, level):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = f"2.25.781.{series}.{z + 100000}"
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = "2.25.782"
    ds.SeriesInstanceUID = f"2.25.783.{series}"
    ds.FrameOfReferenceUID = "2.25.784"
    ds.PatientID = "SYNTHETIC"
    ds.PatientName = "Synthetic^Test"
    ds.Modality = "CT"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.SeriesNumber = series
    ds.SeriesDescription = f"Stack {series}"
    ds.InstanceNumber = z + 200000
    ds.ImagePositionPatient = [0, 0, z]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.SliceThickness = 1
    ds.PixelSpacing = [1, 1]
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = ds.Columns = 32
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, 0
    ds.WindowCenter, ds.WindowWidth = 128, 256
    ds.PixelData = struct.pack(
        "<1024H", *range(0, 256, 8), *([level] * (30 * 32)), *range(255, 0, -8)
    )
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def generate(root: Path):
    for index, name in enumerate(("Open A", "Add B and C/B")):
        directory = root / name
        directory.mkdir(parents=True)
        for z in range(DEPTH):
            (directory / f"IM{z:06}").write_bytes(
                image(index + 1, z, LEVELS[index] + STEP * z)
            )
    tail = root / "Add B and C/C"
    tail.mkdir()
    # Fixed-width IS, DS and UID fields avoid reserializing invariant elements.
    template = image(3, 300000, 240)
    fields = (b"400000", b"500000", b"300000")
    if [template.count(s) for s in fields] != [2, 1, 1]:
        raise ValueError("unexpected SOP pair, instance number or plane coordinate")
    for i in range(TAIL):
        data = template
        for field in fields:
            data = data.replace(field, str(int(field) + i).encode("ascii"))
        (tail / f"IM{i:06}").write_bytes(data)
    for i in (0, TAIL - 1):
        ds = dcmread(tail / f"IM{i:06}")
        if (
            ds.SOPInstanceUID != ds.file_meta.MediaStorageSOPInstanceUID
            or ds.SOPInstanceUID != f"2.25.781.3.{400000 + i}"
            or ds.InstanceNumber != 500000 + i
            or ds.ImagePositionPatient[2] != 300000 + i
        ):
            raise ValueError("misencoded last series")
