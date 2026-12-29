"""Collect three independent runs and compare native/WASM checksums."""
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
samples = {(name, mode): [] for mode in range(3) for name in ("native", "browser")}
checksums = {}
for trial in range(3):
    print("trial", trial + 1, flush=True)
    native = subprocess.check_output([target/"probe"], text=True)
    print(native, flush=True)
    oracle = subprocess.check_output([sys.executable, Path(__file__).with_name("verify.py")],
                                     text=True)
    print(oracle, flush=True)
    browser = json.loads(oracle.splitlines()[-1])["times"]
    for mode, (line, row) in enumerate(zip(native.splitlines(), browser, strict=True)):
        assert line.startswith(f"mode={mode} n=200000 ") and row["mode"] == mode
        checksum = float(re.search(r"checksum=(\S+)", line)[1])
        assert checksums.setdefault(mode, checksum) == checksum == row["sum"]
        assert row["n"] == 200000
        samples["native", mode].extend(json.loads(line.split("ns_per_point=")[1]))
        samples["browser", mode].extend(row["ns"])
    print("Native and browser Consus chain passed 1024 bitwise checks each", flush=True)

for (name, mode), values in samples.items():
    assert len(values) == 33 and min(values) > 0
    print(f"{name} mode {mode} ns/point median {statistics.median(values):.2f} "
          f"range {min(values):.2f}..{max(values):.2f}")
