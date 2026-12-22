"""Alternate release binaries in fresh processes on the same Linux host."""

import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def measure(binary, case):
    with tempfile.TemporaryDirectory() as tmp:
        rss = Path(tmp) / "rss"
        ns = subprocess.check_output(
            ["/usr/bin/time", "-f", "%M", "-o", rss, binary, *case], text=True
        )
        return {"duration_ms": int(ns) / 1e6, "peak_rss_kib": int(rss.read_text())}


def main(before, after):
    for estimator in ("default", "mattes"):
        for motion, side in (("translation", "112"), ("affine", "80")):
            case = [estimator, motion, side]
            data = {"base": [], "candidate": []}
            for k in range(6):
                order = [("base", before), ("candidate", after)]
                if k % 2:
                    order.reverse()
                for name, binary in order:
                    sample = measure(binary, case)
                    if k:  # one warm-up per binary
                        data[name].append(sample)
            ratios = {}
            for field in ("duration_ms", "peak_rss_kib"):
                base, candidate = (
                    statistics.median(row[field] for row in data[name])
                    for name in ("base", "candidate")
                )
                ratios[field] = candidate / base
            print(json.dumps({"case": case, "measurements": data, "ratios": ratios}), flush=True)
            if ratios["peak_rss_kib"] > 1.05:
                raise RuntimeError(f"peak memory regression in {case}")


if __name__ == "__main__":
    main(*sys.argv[1:])
