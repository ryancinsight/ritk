"""Drive the native ROI tool with the open FDG-PET-CT-Lesions data."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from pydicom import dcmread

from derive_pet import gates, generate, suv_factor
from fetch_open_pet import STUDIES, load_series
from verify import planes


def reference(pet, primary):
    """Nearest measured PET centre per primary pixel, retaining multiplicity."""
    start = primary.Rows // 2 - 8
    indices = np.arange(start, start + 16)

    def axis(dimension):
        relative = (float(primary.ImagePositionPatient[dimension])
                    - float(pet.ImagePositionPatient[dimension])
                    + float(primary.PixelSpacing[1 - dimension]) * indices)
        return np.floor(relative / float(pet.PixelSpacing[1 - dimension]) + 0.5).astype(int)

    if (any(list(image.ImageOrientationPatient) != [1, 0, 0, 0, 1, 0] for image in [pet, primary])
            or pet.ImagePositionPatient[2] != primary.ImagePositionPatient[2]):
        raise ValueError("Expected a common axial plane")
    rows, cols = axis(1), axis(0)
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= pet.Rows or cols.max() >= pet.Columns:
        raise ValueError("Expected full overlap")
    stored = pet.pixel_array[np.ix_(rows, cols)].astype(np.float64)
    activity = stored * float(pet.RescaleSlope) + float(pet.RescaleIntercept)
    suv = activity * suv_factor(pet)
    return f"{suv.mean():.3f}", f"{suv.max():.3f}"


def run(source, study):
    with tempfile.TemporaryDirectory() as temp:
        generate(source, Path(temp), study)
        folder = Path(temp) / study
        shutil.copytree(source / study / "CT", folder / "CT")
        ct = load_series(source, study, "CT")[4]
        frames = load_series(source, study, "PT")
        pet = frames[4 * gates(frames)]
        env = dict(os.environ, RITK_PET_STUDY=str(folder), RITK_PET_PLANES=temp,
                   RITK_PET_UID=str(dcmread(folder / "PT.dcm", stop_before_pixels=True).SeriesInstanceUID),
                   RITK_CT_UID=str(ct.SeriesInstanceUID))
        count = 0
        for a, b in [(ct, pet), (pet, ct)]:
            for index, grid in enumerate(planes(a, b)):
                rgba = np.full((*grid.shape[:2], 4), 255, dtype=np.uint8)
                rgba[:, :, :3] = grid
                count += grid.shape[0] * grid.shape[1]
                rgba.tofile(Path(temp) / f"{a.Modality}-{index}.rgba")
        tests = "test(open_pet_native_planes)"
        if study == "fdg":
            primary = reference(pet, pet)
            fused = reference(pet, ct)
            env.update(RITK_PRIMARY_MEAN=primary[0], RITK_PRIMARY_MAX=primary[1],
                       RITK_FUSED_MEAN=fused[0], RITK_FUSED_MAX=fused[1])
            tests += " | test(open_fdg_native_regions)"
        subprocess.run(["cargo", "nextest", "run", "--locked", "-p", "ritk-io", "-p", "ritk-snap",
                        "--lib", "--run-ignored", "only", "-E", tests], env=env, check=True)
        print(f"{study} verified {count} full-resolution pixels before UI composition")
        if study == "fdg":
            print(f"FDG 256/256 centres, SUVbw mean/max on PET {primary}, on CT {fused}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    for name in STUDIES:
        if name != "rider-gated":  # The CLI must reject both orders of this pair.
            run(args.source, name)
