"""Alternate two prebuilt test binaries on the same CPU and input."""
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np

with tempfile.TemporaryDirectory() as tmp:
    fixture, timing = Path(tmp) / "image.nii", Path(tmp) / "time"
    env = dict(os.environ, NIFTI_INPUT=str(fixture), NIFTI_TIME=str(timing))
    for kind in ("u1", "i2", "u2", "i4", "u4", "f4"):
        for slope in (1., -0.5):
            data = np.arange(128**3).astype(kind).reshape((128,) * 3)
            image = nib.Nifti1Image(data, np.eye(4))
            image.header.set_slope_inter(slope, 0 if slope == 1 else 8)
            nib.save(image, fixture)
            times = [[], []]
            for i in range(10):
                for index in (i % 2, 1 - i % 2):
                    timing.unlink(missing_ok=True)
                    subprocess.run([sys.argv[index + 1], "--ignored", "--exact", "measure_decode"],
                                   env=env, check=True, stdout=subprocess.DEVNULL)
                    times[index].append(int(timing.read_text()) / 32e6)
            before, after = map(median, times)
            print(f"{kind} slope={slope} median ms {before:.4f} -> {after:.4f} "
                  f"ratio={after/before:.3f} samples={times}", flush=True)
