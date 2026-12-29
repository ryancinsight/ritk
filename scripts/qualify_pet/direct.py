"""Supplementary IBSI SUV digital reference object 7_2_0, oncoray/suv_computation.

CC BY 4.0. https://github.com/oncoray/suv_computation/tree/db3be81847f40a8484921a069ec99a39d0855aba/DRO
The original PET and mask are used without modification.
"""

import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from pydicom import dcmread

BASE = ("https://raw.githubusercontent.com/oncoray/suv_computation/"
        "db3be81847f40a8484921a069ec99a39d0855aba/DRO/data/DRO_7_2_0/")


def fetch(name, digest):
    data = subprocess.run(["curl", "-fsSL", "--max-time", "45", BASE + name],
                          check=True, stdout=subprocess.PIPE, timeout=60).stdout
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected IBSI source bytes for {name}")
    return data


def verify(probe):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "PT.dcm"
        path.write_bytes(fetch("PT/PT_dro_7_2_0.dcm",
                               "3774be80c46180d1119c55a3ee03bc1fbd502dc2ee6c948f77a71eb93532832c"))
        raw = dcmread(path).pixel_array
        result = subprocess.run([probe, path], stdout=subprocess.PIPE, check=True, timeout=60)
    values = np.frombuffer(result.stdout, dtype=[("display", "<f4"), ("available", "u1"),
                                                ("suv", "<f8")]).reshape(20, 256, 256)
    np.testing.assert_array_equal(values["available"], 1)
    # The reference slope is 0.1 g/mL, hence exact integer SI samples.
    np.testing.assert_array_equal(values["suv"], raw.astype(np.float64) / 10)
    # This exact hash identifies a NIfTI-1 signed little-endian short array
    # with vox_offset 352, unit scale and x-fast storage in the PET frame order.
    mask = fetch("mask/DRO_mask.nii.gz",
                 "9b9237a4ed435de6ba04896909ac1f71c0f1cd1faf5db054feedb59e5afaef97")
    region = np.frombuffer(gzip.decompress(mask), "<i2", offset=352).reshape(values.shape)
    distinct, counts = np.unique(values["suv"][region != 0], return_counts=True)
    np.testing.assert_array_equal(distinct, [0.2, 1, 4])
    np.testing.assert_array_equal(counts, [515, 202172, 515])
    print(f"IBSI 7_2_0 verified {values.size} samples and {counts.sum()} ROI voxels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    verify(parser.parse_args().probe.resolve())
