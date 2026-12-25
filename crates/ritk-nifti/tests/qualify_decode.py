"""Build and compare two native readers on one runner, including their live heap."""
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

TESTS = Path("crates/ritk-nifti/tests")
CARGO = ["cargo", "test", "--locked", "--release", "-p", "ritk-nifti"]


def measure(tree):
    print(f"Measuring {tree}", flush=True)
    subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, check=True)
    result = subprocess.run(
        [*CARGO, "--test", "decode_memory", "--", "--nocapture"],
        cwd=tree, check=True, stdout=subprocess.PIPE, text=True,
    )
    print(result.stdout, flush=True)
    rows = re.findall(r"datatype=(\d+) .*calibrated=\((\d+), (\d+)\)", result.stdout)
    heap = {int(code): (int(count), int(peak)) for code, count, peak in rows}
    if len(heap) != 10 or any(count < 1 or peak < 128**3 * 4 for count, peak in heap.values()):
        raise ValueError(f"Missing or invalid allocation measurements in {tree}")
    build = subprocess.run(
        [*CARGO, "--test", "decode_time", "--no-run", "--message-format=json-render-diagnostics"],
        cwd=tree, check=True, stdout=subprocess.PIPE, encoding="utf-8",
    )
    artifacts = map(json.loads, build.stdout.splitlines())
    binary, = (a["executable"] for a in artifacts
               if a.get("target", {}).get("name") == "decode_time" and a.get("executable"))
    return binary, heap


def main():
    print(platform.platform(), platform.machine(), platform.processor(), flush=True)
    subprocess.run(["rustc", "-Vv"], check=True)
    baseline = Path(sys.argv[1]).resolve()
    for name in ("decode_time.rs", "decode_memory.rs"):
        shutil.copyfile(TESTS / name, baseline / TESTS / name)
    before, old = measure(baseline)
    after, new = measure(Path.cwd())
    if Path(before).samefile(after):
        raise ValueError("Benchmark binaries must be distinct")
    if old.keys() != new.keys() or any(
        new[k][0] > old[k][0] or new[k][1] > old[k][1] for k in old
    ):
        raise SystemExit(f"Allocation regression: {old} -> {new}")
    subprocess.run([*CARGO, "--lib", "header::intensity_tests"], check=True)
    subprocess.run([sys.executable, TESTS / "compare_decode.py", "--all-types", before, after],
                   check=True)


if __name__ == "__main__":
    main()
