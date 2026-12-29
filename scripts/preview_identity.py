"""Confirm the packaged AsterSlice application and its locked Métis CLI source."""
import json
import os
from pathlib import Path
import re
import tomllib


def check_ref(ref: str, version: str) -> None:
    if (not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version)
            or ref != f"refs/heads/release/asterslice-{version}"):
        raise ValueError("Expected release/asterslice-<major.minor.patch> for this version")


def validate(root: Path, metis: str) -> str:
    application = json.loads((root / "metis.json").read_bytes())
    viewer = tomllib.loads((root / "crates/ritk-snap/Cargo.toml").read_text("utf-8"))["package"]
    packages = tomllib.loads((root / "Cargo.lock").read_text("utf-8"))["package"]
    # The packager shares the Git revision of the web workspace. The native
    # platform itself comes from crates.io and has no Git source fragment.
    web, = (p for p in packages if p["name"] == "metis-web")
    if (not re.fullmatch("[0-9a-f]{40}", metis)
            or web["source"] != f"git+https://github.com/ryancinsight/metis.git#{metis}"):
        raise ValueError("Unexpected Métis CLI revision")
    locked, = (p for p in packages if p["name"] == "ritk-snap")
    version = application["version"]
    if (viewer["name"] != "ritk-snap" or viewer["version"] != version
            or locked["version"] != version or "source" in locked
            or application["id"] != "org.ritk.snap" or application["resources"]
            or application["binaries"] != [{"package": "ritk-snap", "bin": "asterslice"}]):
        raise ValueError("Unexpected desktop application or version")
    return version


if __name__ == "__main__":
    value = validate(Path(__file__).resolve().parents[1], os.environ["METIS_REVISION"])
    if os.environ.get("VERIFY_PACKAGE_RUN"):
        check_ref(os.environ["GITHUB_REF"], value)
    print(value)
