"""Compare every public viewer sample against the original, verified planes."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from derive_pet import gates, generate, suv_factor
from fetch_open_pet import STUDIES, load_series


def modality(source):
    raw = source.pixel_array.astype(np.float32)
    return raw * np.float32(source.RescaleSlope) + np.float32(source.RescaleIntercept)


def check(probe, path, classic):
    factor = suv_factor(classic[0])
    slots = gates(classic)
    layout = [("activity", "<f4"), ("available", "u1")]
    if factor is not None:
        layout.append(("suv", "<f8"))
    data = subprocess.run([probe, path], stdout=subprocess.PIPE, timeout=60, check=True)
    samples = np.frombuffer(data.stdout, dtype=layout).reshape(
        slots, len(classic) // slots, classic[0].Rows, classic[0].Columns)
    if not np.all(samples["available"] == int(factor is not None)):
        raise ValueError("Unexpected SUV availability")
    for index, frame in enumerate(classic):
        z, slot = divmod(index, slots)
        current = samples[slot, z]
        np.testing.assert_array_equal(current["activity"], modality(frame))
        if factor is not None:
            raw = frame.pixel_array.astype(np.float64)
            activity = raw * float(frame.RescaleSlope) + float(frame.RescaleIntercept)
            # Reader stores densities as single-precision kg/m³. Compare the
            # nearest representable SI value, including ties, before the
            # final conversion back to g/mL. g/mL and kg/m³ differ by 1000.
            expected = (activity * factor * 1000).astype(np.float32)
            np.testing.assert_array_equal((current["suv"] * 1000).astype(np.float32), expected)
    return slots, samples.size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        for study in STUDIES:
            generate(args.source, Path(work), study)
            count, size = check(args.probe.resolve(), Path(work) / study / "PT.dcm",
                                load_series(args.source, study, "PT"))
            print(f"{study} verified {size} samples in {count} reconstructions")
