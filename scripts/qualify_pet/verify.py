"""Check two fusion orders in the actual desktop executable, using TCIA sources.

Run fetch_open_pet.py SOURCE first. Each temporary directory receives a newly
derived PET object and the corresponding nine original anatomical planes.
Dependencies beyond those of derive_pet.py are Pillow and the AsterSlice CLI.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image
from pydicom import dcmread

from derive_pet import gates, generate
from samples import modality
from fetch_open_pet import STUDIES, load_series


def gray(image):
    # Derive from the original classic object, independently of the viewer and
    # of both functional group encodings. The viewer stores modality samples
    # and opening-window parameters at single precision.
    raw = image.pixel_array
    pixels = modality(image)
    valid = raw != int(image.get("PixelPaddingValue", 1 << 20))
    if image.Modality == "CT":
        def first(value):
            return float(value if image["WindowCenter"].VM == 1 else value[0])

        center, width = first(image.WindowCenter), first(image.WindowWidth)
    else:
        # The derived reconstruction has no acquired VOI. AsterSlice trims
        # floor(N/200) samples from each tail before selecting a LINEAR range.
        samples = np.sort(pixels[valid])
        trim = len(samples) // 200
        lo, hi = float(samples[trim]), float(samples[-1-trim])
        if lo >= hi:
            raise ValueError("Expected PET contrast in both tails")
        center = float(np.float32((lo + hi) / 2) + np.float32(0.5))
        width = float(np.float32(hi - lo) + np.float32(1))
    value = (pixels.astype(np.float64) - (center - 0.5)) / (width - 1) + 0.5
    return np.where(valid, np.floor(255 * value.clip(0, 1) + 0.5), 0).astype(np.int16), valid


def compare(primary, secondary, image):
    # The pinned studies have positive axial LPS axes and square pixel grids.
    # Work in millimetres, without inverting the implementation's affine.
    for source in (primary, secondary):
        if (list(source.ImageOrientationPatient) != [1, 0, 0, 0, 1, 0]
                or source.Rows != source.Columns or source.PixelSpacing[0] != source.PixelSpacing[1]):
            raise ValueError("Unexpected study geometry")
    left, _ = gray(primary)
    right, valid = gray(secondary)
    y, x = np.indices(left.shape)

    def mapped(dimension, indices):
        offset = float(primary.ImagePositionPatient[dimension]) - float(secondary.ImagePositionPatient[dimension])
        position = offset + indices * float(primary.PixelSpacing[0])
        return np.floor(position / float(secondary.PixelSpacing[0]) + 0.5).astype(int)

    i, j = mapped(1, y), mapped(0, x)
    inside = (i >= 0) & (i < right.shape[0]) & (j >= 0) & (j < right.shape[1])
    inside[inside] &= valid[i[inside], j[inside]]
    expected = left.copy()
    expected[inside] = (left[inside] + right[i[inside], j[inside]] + 1) // 2
    if not np.any(expected != left):
        raise ValueError("No visible difference from primary")

    # The host centers three square images below a 28 px header with 4 px
    # gutters. Evaluate the texel containing every destination pixel center.
    width, height = image.size
    if (width, height) != (1280, 800):
        raise ValueError(f"Unqualified capture size {image.size}")
    side = (width - 8) // 3
    top = (height + 28 - side) // 2
    frame = np.asarray(image.convert("RGBA"))[top:top+side]
    for pane, grid in enumerate((left, right, expected)):
        origin = pane * (side + 4)
        sample = np.floor((np.arange(side) + 0.5) / (side / len(grid))).astype(int)
        target = grid[np.ix_(sample, sample)]
        actual = frame[:, origin:origin+side]
        different = np.any(actual[:, :, :3] != target[:, :, None], axis=2) | (actual[:, :, 3] != 255)
        if different.any():
            row, col = np.argwhere(different)[0]
            raise ValueError(f"P{pane+1} {different.sum()} differences, first at ({row},{col}): "
                             f"expected {target[row,col]}, got {actual[row,col].tolist()}")
    return 3 * side * side


def qualify(binary, source, study):
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        generate(source, base, study)
        folder = base / study
        shutil.copytree(source / study / "CT", folder / "CT")
        ct = load_series(source, study, "CT")[4]
        frames = load_series(source, study, "PT")
        pet = frames[4 * gates(frames)]
        pid = dcmread(folder / "PT.dcm", stop_before_pixels=True).SeriesInstanceUID
        for primary, secondary, a, b in [(ct, pet, ct.SeriesInstanceUID, pid),
                                          (pet, ct, pid, ct.SeriesInstanceUID)]:
            output = base / f"{primary.Modality}.png"
            result = subprocess.run([
                binary, folder, "--metis-native", "--capture", output,
                "--series-instance-uid", a, "--compare-series-instance-uid", b, "--fusion",
            ], capture_output=True, text=True, timeout=60)
            if study == "rider-gated":
                # The original CT and PET centres differ by 0.06 mm.
                if not result.returncode or output.exists() or "does not coincide" not in result.stderr:
                    raise ValueError(f"Expected plane mismatch in {study}: {result.stderr}")
                print(f"{study} {secondary.Modality} over {primary.Modality} refused noncoincident planes")
                continue
            if result.returncode:
                raise ValueError(result.stderr)
            with Image.open(output) as image:
                count = compare(primary, secondary, image)
            print(f"{study} {secondary.Modality} over {primary.Modality} verified {count} pixels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    for name in STUDIES:
        qualify(args.binary.resolve(), args.source, name)
