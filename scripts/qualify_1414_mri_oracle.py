"""Independent diagnostic for the public MRI-DIR phantom, not a golden update.

pydicom handles Part 10 decoding and DICOM modality/VOI transformations.
The image geometry is derived from the patient's actual plane positions.
Report historical and current authored-window candidates without asserting
that a newly observed application digest is correct.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pydicom
from pydicom.pixels import apply_modality_lut, apply_windowing


ROOT = Path("test_data/2_head_mri_t2/DICOM")
OUT = Path("oracle")
OBSERVED_AXIAL = "5e3f6488f75e1a1a88b04eb7e984ba4d1f101bd1a51a112ba1238401a83c43ad"


def main():
    files = sorted(ROOT.glob("*.dcm"))
    if len(files) != 94:
        raise ValueError("expected 94 public phantom instances")
    pairs = [(path, pydicom.dcmread(path)) for path in files]
    directions = np.array([np.asarray(ds.ImageOrientationPatient, dtype=float) for _, ds in pairs])
    if not np.allclose(directions, directions[0], rtol=0, atol=1e-8):
        raise ValueError("inconsistent plane orientations")
    normal = np.cross(directions[0, :3], directions[0, 3:])
    pairs.sort(key=lambda pair: np.dot(np.asarray(pair[1].ImagePositionPatient, dtype=float), normal))
    positions = np.array([np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal) for _, ds in pairs])
    if np.any(np.diff(positions) <= 0):
        raise ValueError("non-increasing physical plane positions")
    if not np.allclose(np.diff(positions), np.median(np.diff(positions)), rtol=1e-4, atol=1e-4):
        raise ValueError("unexpected irregular spacing; do not assume rectangular volume")
    arrays = []
    for _, ds in pairs:
        if (
            ds.PhotometricInterpretation != "MONOCHROME2"
            or getattr(ds, "VOILUTFunction", "LINEAR") != "LINEAR"
            or hasattr(ds, "VOILUTSequence")
            or hasattr(ds, "PixelPaddingValue")
            or hasattr(ds, "ModalityLUTSequence")
        ):
            raise ValueError("unexpected DICOM presentation; independent diagnostic needs review")
        arrays.append(apply_modality_lut(ds.pixel_array, ds).astype(np.float64))
    volume = np.stack(arrays)
    if volume.shape != (94, 512, 512):
        raise ValueError(f"unexpected volume shape: {volume.shape}")
    center_path, center_ds = pairs[len(pairs) // 2]
    center = float(center_ds.WindowCenter)
    width = float(center_ds.WindowWidth)
    old = json.loads(Path("docs/manual/images/dicom-metis-real-browser-mri-edge.json").read_text())["views"]
    planes = {
        "axial": volume[47, :, :],
        "coronal": volume[:, 256, :],
        "sagittal": volume[:, :, 256],
    }
    report = {
        "fixture_count": len(files), "shape": list(volume.shape),
        "center_instance": center_path.name, "position_mm": positions[47],
        "normal": normal.tolist(), "spacing_mm": float(np.median(np.diff(positions))),
        "authored_window": [center, width], "observed_axial": OBSERVED_AXIAL,
        "candidates": {},
    }
    OUT.mkdir()
    for variant, (c, w) in {
        "authored_center_plane": (center, width),
        "legacy_mr_t2_protocol": (600.0, 1200.0),
    }.items():
        reference = center_ds.copy()
        reference.WindowCenter, reference.WindowWidth = c, w
        # pydicom uses the signed/unsigned stored domain, then modality rescale,
        # for its output range. Normalize that range to the display byte domain.
        bits = int(reference.BitsStored)
        low = -(1 << (bits - 1)) if reference.PixelRepresentation else 0
        high = (1 << (bits - 1)) - 1 if reference.PixelRepresentation else (1 << bits) - 1
        slope = float(getattr(reference, "RescaleSlope", 1))
        intercept = float(getattr(reference, "RescaleIntercept", 0))
        low, high = low * slope + intercept, high * slope + intercept
        if high <= low:
            raise ValueError("unexpected modality output range")
        matches = {}
        for name, raw in planes.items():
            mapped = apply_windowing(raw, reference)
            normalized = np.clip((mapped - low) / (high - low), 0.0, 1.0)
            gray = np.floor(normalized * 255.0 + 0.5).astype(np.uint8)
            rgba = np.empty((*gray.shape, 4), dtype=np.uint8)
            rgba[..., :3] = gray[..., None]
            rgba[..., 3] = 255
            digest = hashlib.sha256(rgba.tobytes(order="C")).hexdigest()
            matches[name] = {
                "rgba_sha256": digest,
                "historical_match": digest == old[name]["rgba_sha256"],
                "observed_axial_match": name == "axial" and digest == OBSERVED_AXIAL,
                "non_black": int(np.count_nonzero(gray)),
            }
            Image.fromarray(rgba).save(OUT / f"{variant}-{name}.png")
        report["candidates"][variant] = {"window": [c, w], "planes": matches}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
