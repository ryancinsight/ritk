"""Transfer-syntax matrix: RITK decoded samples against GDCM.

Each grayscale syntax RITK declares is read by ``ritk.io.read_image`` and by
GDCM through SimpleITK. Generated inputs come from independent encoders:
pydicom (native, DEFLATE, RLE), GDCM (lossless JPEG SV1, JPEG 2000) and
Pillow/libjpeg (baseline JPEG). The OpenJPH HTJ2K codestreams under
``ritk-codecs/tests/fixtures`` and the CharLS, OpenJPEG and IJG files bundled
with pydicom supply the remaining syntaxes. Lossless inputs must also equal
the encoder's source samples. Lossy inputs must stay within one stored unit
of GDCM.

Not covered here: JPEG lossless .57 (no independent encoder or sample), the
encapsulated uncompressed and deflated-frame syntaxes and JPEG XL (GDCM and
pydicom do not read them), and color inputs (``read_image`` is scalar-only).
"""

import io
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import UID, CTImageStorage

from ritk.io import read_image

ROOT = Path(__file__).resolve().parents[3]
HT_FIXTURES = ROOT / "crates/ritk-codecs/tests/fixtures/jpeg2000/profiles"
PYDICOM_FILES = Path(pydicom.__file__).parent / "data" / "test_files"
ROWS, COLS = 24, 20
_y, _x = np.mgrid[0:ROWS, 0:COLS]
# Signed CT words with air, bone and both 16-bit extremes.
SIGNED_CT = ((_x * 211 + _y * 97 + (_x ^ _y) * 13) % 4096 - 1024).astype(np.int16)
SIGNED_CT[0, :4] = (-32768, -1025, -1, 32767)
GRAY8 = ((_x * 9 + _y * 5) % 256).astype(np.uint8)


def _dataset(uid, samples, bits_stored=None, rows=ROWS, cols=COLS):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = "2.25.44010"
    meta.TransferSyntaxUID = UID(uid)
    ds = FileDataset("matrix", {}, preamble=bytes(128), file_meta=meta)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = "2.25.44011"
    ds.SeriesInstanceUID = "2.25.44012"
    ds.FrameOfReferenceUID = "2.25.44013"
    ds.Modality = "CT"
    ds.InstanceNumber = 1
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, 0]
    ds.PixelSpacing = [1, 1]
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = samples.dtype.itemsize * 8
    ds.BitsStored = bits_stored or ds.BitsAllocated
    ds.HighBit = ds.BitsStored - 1
    ds.PixelRepresentation = int(samples.dtype.kind == "i")
    return ds


def _native(uid, samples):
    ds = _dataset(uid, samples)
    ds.PixelData = samples.tobytes()
    return ds


def _signed(uid):
    return lambda _folder: _native(uid, SIGNED_CT)


def _encapsulated(uid, samples, fragment, bits_stored=None):
    ds = _dataset(uid, samples, bits_stored, *samples.shape)
    ds.PixelData = encapsulate([fragment])
    ds["PixelData"].VR = "OB"
    return ds


def _gdcm_reencoded(uid, compressor, samples=SIGNED_CT):
    """Encode with GDCM, then keep only its encapsulated Pixel Data."""

    def build(folder):
        source = folder / "gdcm-source.dcm"
        writer = sitk.ImageFileWriter()
        writer.SetImageIO("GDCMImageIO")
        writer.SetFileName(str(source))
        writer.UseCompressionOn()
        writer.SetCompressor(compressor)
        writer.Execute(sitk.GetImageFromArray(samples))
        encoded = pydicom.dcmread(source)
        source.unlink()
        assert encoded.file_meta.TransferSyntaxUID == uid
        ds = _dataset(uid, samples)
        ds.PixelData = encoded.PixelData
        ds["PixelData"].VR = "OB"
        return ds

    return build


def _rle(samples):
    def build(_folder):
        ds = _native(pydicom.uid.ExplicitVRLittleEndian, samples)
        ds.compress(pydicom.uid.RLELossless, samples)
        return ds

    return build


def _pillow_baseline(samples):
    buffer = io.BytesIO()
    Image.fromarray(samples, mode="L").save(buffer, "JPEG", quality=90)
    return lambda _folder: _encapsulated("1.2.840.10008.1.2.4.50", samples, buffer.getvalue())


# OpenJPH encoded this 12-bit 35 x 33 pattern (fixture README).
_hy, _hx = np.mgrid[0:33, 0:35]
HT_SOURCE = ((31 * _hx + 73 * _hy + 17 * (_hx ^ _hy)) % 4096).astype(np.uint16)


def _openjph(name, uid):
    stream = (HT_FIXTURES / name).read_bytes()
    return lambda _folder: _encapsulated(uid, HT_SOURCE, stream, bits_stored=12)


def _bundled(name):
    def build(_folder):
        path = PYDICOM_FILES / name
        if not path.is_file():
            pytest.skip(f"pydicom {pydicom.__version__} does not bundle {name}")
        ds = pydicom.dcmread(path)
        # Some CharLS samples omit the series identity a volume reader needs.
        ds.setdefault("SeriesInstanceUID", "2.25.44014")
        return ds

    return build


# (id, builder, exact source samples or None, max |RITK - GDCM|). HTJ2K .202
# requires TLM markers, so it uses the tile-part RPCL stream.
CASES = [
    ("implicit-le", _signed(pydicom.uid.ImplicitVRLittleEndian), SIGNED_CT, 0),
    ("explicit-le", _signed(pydicom.uid.ExplicitVRLittleEndian), SIGNED_CT, 0),
    ("deflated-le", _signed(pydicom.uid.DeflatedExplicitVRLittleEndian), SIGNED_CT, 0),
    ("explicit-be", _bundled("MR_small_bigendian.dcm"), None, 0),
    ("rle", _rle(SIGNED_CT), SIGNED_CT, 0),
    ("jpeg-baseline", _pillow_baseline(GRAY8), None, 1),
    ("jpeg-extended-12bit", _bundled("JPGExtended.dcm"), None, 1),
    ("jpeg-lossless-sv1", _gdcm_reencoded("1.2.840.10008.1.2.4.70", "JPEG"), SIGNED_CT, 0),
    ("jpeg-ls-lossless", _bundled("MR_small_jpeg_ls_lossless.dcm"), None, 0),
    ("jpeg-ls-near-8bit", _bundled("JPEGLSNearLossless_08.dcm"), None, 0),
    ("jpeg-ls-near-16bit", _bundled("JPEGLSNearLossless_16.dcm"), None, 0),
    ("j2k-lossless-signed-ct", _gdcm_reencoded("1.2.840.10008.1.2.4.90", "JPEG2000"), SIGNED_CT, 0),
    ("j2k-lossless-mr", _bundled("MR_small_jp2klossless.dcm"), None, 0),
    ("j2k-lossy-signed-ct", _bundled("693_J2KI.dcm"), None, 1),
    ("j2k-lossy-nm", _bundled("JPEG2000.dcm"), None, 1),
    ("htj2k-lossless", _openjph("ht-LRCP.j2c", "1.2.840.10008.1.2.4.201"), HT_SOURCE, 0),
    ("htj2k-lossless-rpcl", _openjph("ht-rpcl-parts.j2c", "1.2.840.10008.1.2.4.202"), HT_SOURCE, 0),
    ("htj2k", _openjph("ht-irreversible.j2c", "1.2.840.10008.1.2.4.203"), None, 1),
]


def _read_both(folder, ds):
    path = folder / "instance.dcm"
    try:
        ds.save_as(path, enforce_file_format=True)
    except TypeError:  # pydicom 2.x on the Python 3.9 cell
        ds.save_as(path, write_like_original=False)
    reader = sitk.ImageFileReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileName(str(path))
    gdcm = sitk.GetArrayFromImage(reader.Execute()).reshape(ds.Rows, ds.Columns)
    ritk = read_image(str(folder)).to_numpy().reshape(ds.Rows, ds.Columns)
    return gdcm.astype(np.float64), ritk.astype(np.float64)


@pytest.mark.parametrize(
    ("build", "source", "tolerance"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_declared_syntax_matches_gdcm(tmp_path, build, source, tolerance):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdcm, ritk = _read_both(tmp_path, build(tmp_path))
    if source is not None:
        np.testing.assert_array_equal(gdcm, source)
    assert np.isfinite(ritk).all()
    assert np.abs(ritk - gdcm).max() <= tolerance


def test_j2k_sign_conflict_keeps_codestream_samples(tmp_path):
    """#1526: the codestream says unsigned 13-bit, Pixel Representation says signed.

    GDCM applies the DICOM sign; RITK keeps the codestream value and warns, so
    every disagreeing sample differs by exactly 2^13.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdcm, ritk = _read_both(tmp_path, _bundled("J2K_pixelrep_mismatch.dcm")(tmp_path))
    np.testing.assert_array_equal(ritk, np.where(gdcm < 0, gdcm + 8192, gdcm))
    assert (gdcm < 0).any()
