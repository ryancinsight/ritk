"""Linux regression for RITK #1842. Use release binaries built with the same probe.

python3 verify_minc_stream.py ./candidate [--baseline ./buffered --legacy ./old]
Run with a local filesystem and one CPU affinity if possible. Times include close,
without fsync. Only the probe is timed. Compare medians, never a single run.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import h5py
import numpy as np


def verify(path, shape, mode):
    nz, ny, nx = shape
    output_shape = (nz, ny, nx) if mode == "flat" else (nz, nx, ny)
    with h5py.File(path, "r") as file:
        root = file["minc-2.0"]
        dataset = root["image/0/image"]
        assert dataset.shape == output_shape
        assert dataset.dtype.str == "<f4"
        creation = dataset.id.get_create_plist()
        assert creation.get_layout() == h5py.h5d.CONTIGUOUS
        assert creation.get_nfilters() == 0
        assert dataset.id.get_storage_size() == 4 * nz * ny * nx
        assert dataset.attrs["dimorder"] == b"zspace,yspace,xspace"
        # Reconstruct voxel -> RAS from the file. Expected affine obtained
        # independently by flipping the first two rows of the input LPS affine.
        axes = [root["dimensions"][name].attrs for name in ("zspace", "yspace", "xspace")]
        assert tuple(a["length"] for a in axes) == output_shape
        steps = np.array([a["step"] for a in axes])
        starts = np.array([a["start"] for a in axes])
        directions = np.column_stack([a["direction_cosines"] for a in axes])
        np.testing.assert_array_equal(steps, [2.5, 0.625, 1.125])
        np.testing.assert_allclose(starts, [101, -13.95, 6.1], rtol=0, atol=1e-12)
        affine = np.column_stack((directions * steps, directions @ starts))
        expected = [[0, 0.375, -0.9, -13.25], [0, -0.5, -0.675, 7.5], [2.5, 0, 0, 101]]
        np.testing.assert_allclose(affine, expected, atol=1e-12, rtol=0)
        # Independent file-order oracle, one plane at a time. Compare all
        # bits, including -0, a NaN payload, the smallest subnormal, and -inf.
        for z in range(nz):
            base = z * nx * ny
            idx = np.arange(base, base + nx * ny)
            bits = (((idx % 65521) - 32000) * 0.125).astype("<f4").view("<u4")
            for i, value in [(0, 0x80000000), (262143, 0x7FC01234), (262144, 1), (262145, 0xFF800000)]:
                if base <= i < base + bits.size:
                    bits[i - base] = value
            plane = bits.reshape(ny, nx)
            np.testing.assert_array_equal(dataset[z].view("<u4"), plane if mode == "flat" else plane.T)


def run(exe, path, shape, mode, check=False):
    args = [exe.resolve(), path, *map(str, shape), mode]
    elapsed, rss, before, peak, size = subprocess.check_output(args, text=True).split()
    sample = dict(seconds=float(elapsed), rss_kib=int(rss), start_hwm_kib=int(before),
                  peak_kib=int(peak), extra_kib=max(0, int(peak)-int(rss)), bytes=int(size))
    if check:
        assert abs(int(before) - int(rss)) < 4096, "process high-water mark did not reset"
        assert sample["extra_kib"] <= 8192, sample
        verify(path, shape, mode)
    # Drain outstanding writes before the next process. This is outside
    # the export timer. It avoids charging dirty-page throttling to a peer.
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    path.unlink()
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.rounds < 3 or not __debug__:
        parser.error("Use at least three rounds and enable Python assertions")
    report = dict(h5py=h5py.__version__, hdf5=h5py.version.hdf5_version, numpy=np.__version__, verified=[])
    with tempfile.TemporaryDirectory(dir=".") as directory:
        path = Path(directory) / "output.mnc"
        full = (256, 512, 512)
        for shape, mode in [((3, 5, 7), "flat"), ((3, 257, 349), "flat"),
                            ((9, 513, 517), "strided"), (full, "flat")]:
            report["verified"].append(dict(shape=shape, mode=mode, **run(args.candidate, path, shape, mode, True)))
        builds = {k: v for k, v in vars(args).items() if isinstance(v, Path)}
        samples = {k: [] for k in builds}
        for exe in builds.values():
            run(exe, path, full, "flat")
        for i in range(args.rounds):
            names = list(builds)
            # Rotate and reverse. With three writers every six rounds cover
            # all permutations, giving every writer equal time in each slot.
            shift = (i // 2) % len(names)
            names = names[shift:] + names[:shift]
            if i % 2:
                names.reverse()
            for name in names:
                samples[name].append(run(builds[name], path, full, "flat"))
        medians = {name: median(s["seconds"] for s in rows) for name, rows in samples.items()}
        report.update(samples=samples, median_seconds=medians,
                      median_mib_per_second={k: 256 / v for k, v in medians.items()})
        print(json.dumps(report, indent=2), flush=True)
        assert max(s["extra_kib"] for s in samples["candidate"]) <= 8192
        if args.baseline:
            assert medians["candidate"] < medians["baseline"], "buffered writer regression"
        if args.legacy:
            assert medians["candidate"] <= 1.10 * medians["legacy"], "legacy throughput regression"


if __name__ == "__main__":
    main()
