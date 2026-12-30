"""In a separate reader only, split scalar and lane-wise irreversible lifting updates."""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def build(folder):
    root = Path(__file__).resolve().parents[3]
    home = Path(os.getenv("CARGO_HOME", Path.home() / ".cargo"))
    checksum = "971da314ca1501363f686b6796d309ebbda7d2f88d34671c38d79132f7cb59ff"
    (archive,) = [
        p
        for p in (home / "registry/cache").glob("*/j2k-native-0.11.3.crate")
        if hashlib.sha256(p.read_bytes()).hexdigest() == checksum
    ]
    folder.mkdir(exist_ok=True)
    trial = folder / "j2k-native-0.11.3"
    if trial.exists():
        raise FileExistsError(trial)
    with tarfile.open(archive) as t:
        t.extractall(folder, filter="data")
    for axis, x, add in [
        ("horizontal", "left + right", "s"),
        ("vertical", "s2 + s3", "s1"),
    ]:
        path = trial / "src/j2c/idwt" / (axis + ".rs")
        code = path.read_text()
        for factor in ("NEG_DELTA", "NEG_GAMMA", "NEG_BETA", "NEG_ALPHA"):
            old = f"math::mul_add({x}, {factor}, {add})"
            if code.count(old) != 1:
                raise ValueError("unexpected lifting implementation")
            code = code.replace(old, f"({x}) * {factor} + {add}")
            if axis == "vertical":
                # Even std-only builds handle complete rows eight columns at a time.
                lane = f"(s2 + s3).mul_add({factor.lower()}, s1)"
                if code.count(lane) != 1:
                    raise ValueError("unexpected vertical lifting implementation")
                code = code.replace(lane, f"(s2 + s3) * {factor.lower()} + s1")
        path.write_text(code)
    # Restore the original lock even if this test-only build fails.
    lock = root / "Cargo.lock"
    before = lock.read_bytes()
    opt = ["--config", f"patch.crates-io.j2k-native.path='{trial.as_posix()}'"]
    pkg = ["--package", "ritk-dicom"]
    target = ["--target", "x86_64-pc-windows-msvc"] if sys.platform == "win32" else []
    cargo_target = Path(os.getenv("CARGO_TARGET_DIR", root / "target")).resolve()
    try:
        subprocess.run(
            ["cargo", "tree", "--offline", *opt, *pkg, *target],
            check=True,
            cwd=root,
            stdout=subprocess.PIPE,
            timeout=60,
        )
        lines = before.decode().splitlines()
        start = lines.index('name = "j2k-native"')
        if (
            lines[start + 3] != f'checksum = "{checksum}"'
            or lock.read_text().splitlines() != lines[: start + 2] + lines[start + 4 :]
        ):
            raise ValueError("unrelated package change")
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--offline",
                *opt,
                *pkg,
                *target,
                "--example",
                "read_study_samples",
            ],
            cwd=root,
            check=True,
            timeout=360,
        )
        ext = ".exe" if target else ""
        binary = (
            (cargo_target / target[1] if target else cargo_target)
            / "release/examples"
            / ("read_study_samples" + ext)
        )
        shutil.copy2(binary, folder / ("ritk-split" + ext))
    finally:
        lock.write_bytes(before)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
