"""Verify the authored-window MRI-DIR RGBA oracle independently of RITK.

Run from any directory after installing pydicom==3.0.1 and numpy==2.2.6.
The historical screenshots and their capture metadata are not overwritten.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut, apply_windowing

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "fixtures/mri-dir-authored-window.json"


def verify():
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    root = HERE.parent / expected["dataset"]
    files = sorted(root.glob("*.dcm"))
    assert len(files) == expected["file_count"]
    assert sum(path.stat().st_size for path in files) == expected["bytes"]
    pairs = [(path, pydicom.dcmread(path)) for path in files]
    directions = np.array([np.asarray(ds.ImageOrientationPatient, dtype=float)
                           for _, ds in pairs])
    assert np.allclose(directions, directions[0], rtol=0, atol=1e-8)
    normal = np.cross(directions[0, :3], directions[0, 3:])
    pairs.sort(key=lambda pair: np.dot(np.asarray(pair[1].ImagePositionPatient,
                                                  dtype=float), normal))
    positions = np.array([np.dot(np.asarray(ds.ImagePositionPatient, dtype=float),
                                 normal) for _, ds in pairs])
    assert np.all(np.diff(positions) > 0)
    assert np.allclose(np.diff(positions), expected["spacing_mm"],
                       rtol=1e-4, atol=1e-4)
    arrays = []
    for _, ds in pairs:
        assert ds.PhotometricInterpretation == "MONOCHROME2"
        assert getattr(ds, "VOILUTFunction", "LINEAR") == expected["voi_function"]
        assert not any(hasattr(ds, tag) for tag in
                       ("VOILUTSequence", "PixelPaddingValue", "ModalityLUTSequence"))
        arrays.append(apply_modality_lut(ds.pixel_array, ds).astype(np.float64))
    volume = np.stack(arrays)
    assert list(volume.shape) == expected["shape"]
    z, y, x = (size // 2 for size in volume.shape)
    path, reference = pairs[z]
    assert path.name == expected["center_instance"]
    assert np.isclose(positions[z], expected["center_position_mm"], rtol=0, atol=1e-8)
    assert float(reference.WindowCenter) == expected["window_center"]
    assert float(reference.WindowWidth) == expected["window_width"]
    bits = int(reference.BitsStored)
    low = -(1 << (bits - 1)) if reference.PixelRepresentation else 0
    high = (1 << (bits - 1)) - 1 if reference.PixelRepresentation else (1 << bits) - 1
    slope = float(getattr(reference, "RescaleSlope", 1))
    intercept = float(getattr(reference, "RescaleIntercept", 0))
    low, high = low * slope + intercept, high * slope + intercept
    assert high > low
    actual = {}
    for name, raw in (("axial", volume[z]), ("coronal", volume[:, y, :]),
                      ("sagittal", volume[:, :, x])):
        mapped = apply_windowing(raw, reference)
        normalized = np.clip((mapped - low) / (high - low), 0.0, 1.0)
        gray = np.floor(normalized * 255.0 + 0.5).astype(np.uint8)
        rgba = np.empty((*gray.shape, 4), dtype=np.uint8)
        rgba[..., :3] = gray[..., None]
        rgba[..., 3] = 255
        actual[name] = {
            "width": gray.shape[1],
            "height": gray.shape[0],
            "non_black_pixels": int(np.count_nonzero(gray)),
            "rgba_sha256": hashlib.sha256(rgba.tobytes(order="C")).hexdigest(),
        }
    assert actual == expected["views"], json.dumps(actual, indent=2)
    print(json.dumps(actual, indent=2))


if __name__ == "__main__":
    verify()
