"""Drive the native ROI tool with the open FDG-PET-CT-Lesions data."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from pydicom import dcmread

from derive_pet import generate, suv_factor
from fetch_open_pet import load_series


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


def run(source):
    with tempfile.TemporaryDirectory() as temp:
        generate(source, Path(temp), "fdg")
        folder = Path(temp) / "fdg"
        shutil.copytree(source / "fdg" / "CT", folder / "CT")
        ct = load_series(source, "fdg", "CT")[4]
        pet = load_series(source, "fdg", "PT")[4]
        primary = reference(pet, pet)
        fused = reference(pet, ct)
        env = dict(os.environ, RITK_PET_STUDY=str(folder),
                   RITK_PET_UID=str(dcmread(folder / "PT.dcm", stop_before_pixels=True).SeriesInstanceUID),
                   RITK_CT_UID=str(ct.SeriesInstanceUID),
                   RITK_PRIMARY_MEAN=primary[0], RITK_PRIMARY_MAX=primary[1],
                   RITK_FUSED_MEAN=fused[0], RITK_FUSED_MAX=fused[1])
        subprocess.run(["cargo", "nextest", "run", "--locked", "-p", "ritk-io", "-p", "ritk-snap",
                        "--lib", "--run-ignored", "only", "-E", "test(open_fdg_native_regions)"],
                       env=env, check=True)
        print(f"FDG 256/256 centres, SUVbw mean/max on PET {primary}, on CT {fused}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source)
