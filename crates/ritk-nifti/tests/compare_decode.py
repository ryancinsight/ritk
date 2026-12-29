"""Alternate two prebuilt test binaries on the same CPU and input."""
import argparse
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import nibabel as nib
import numpy as np

from decode_policy import assess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline")
parser.add_argument("candidate")
parser.add_argument("--all-types", action="store_true",
                    help="baseline supports all ten scalar types (post-1650)")
args = parser.parse_args()
binaries = [args.baseline, args.candidate]

failures = []
with tempfile.TemporaryDirectory() as tmp:
    fixture, timing = Path(tmp) / "image.nii", Path(tmp) / "time"
    env = dict(os.environ, NIFTI_INPUT=str(fixture), NIFTI_TIME=str(timing))
    for kind in ("u1", "i2", "u2", "i4", "u4", "f4", "i1", "i8", "u8", "f8"):
        for slope in (1., -0.5):
            data = np.arange(128**3).astype(kind).reshape((128,) * 3)
            image = nib.Nifti1Image(data, np.eye(4), dtype=data.dtype)
            image.header.set_slope_inter(slope, 0 if slope == 1 else 8)
            nib.save(image, fixture)
            times = [[], []]
            comparable = args.all_types or kind not in ("i1", "i8", "u8", "f8")
            # Warm both launch orders before collecting timed pairs.
            for i in range(-2, 30 if comparable else 10):
                for index in (i % 2, 1 - i % 2):
                    if index == 0 and not comparable:
                        continue  # Unsupported by the predecessor
                    timing.unlink(missing_ok=True)
                    subprocess.run([binaries[index], "--ignored", "--exact", "measure_decode"],
                                   env=env, check=True, stdout=subprocess.DEVNULL)
                    elapsed = int(timing.read_text())
                    if elapsed <= 0:
                        raise ValueError("nonpositive decode time")
                    if i >= 0:
                        times[index].append(elapsed)
            if comparable:
                blocks, failed = assess(*times)
                print(f"{kind} slope={slope} paired ratios by order={blocks}", flush=True)
                if failed:
                    failures.append((kind, slope))
            times = [[ns / 32e6 for ns in series] for series in times]
            if not times[0]:
                print(f"{kind} slope={slope} candidate only ms {median(times[1]):.4f} {times[1]}")
                continue
            before, after = map(median, times)
            print(f"{kind} slope={slope} median ms {before:.4f} -> {after:.4f} "
                  f"ratio={after/before:.3f} samples={times}", flush=True)

if failures:
    raise SystemExit(f"Repeated decode slowdown above 15% in both orders: {failures}")
