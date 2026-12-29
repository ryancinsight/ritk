"""Assemble only the reviewed desktop payloads under a read-only Actions token."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import tomllib
from zipfile import ZipFile

import preview_identity

REPO = "ryancinsight/ritk"
ROOT = Path(__file__).resolve().parents[1]


def api(endpoint: str) -> bytes:
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/{endpoint}"], timeout=180)


def check_run(run, run_id: str, sha: str, branch: str) -> None:
    if (str(run["id"]) != run_id or run["head_repository"]["full_name"] != REPO
            or run["event"] != "workflow_dispatch" or run["status"] != "completed"
            or run["conclusion"] != "success" or run["head_branch"] != branch
            or run["head_sha"] != sha or run["path"] != ".github/workflows/metis-package.yml"):
        raise ValueError(f"Unexpected desktop workflow or source for run {run_id}")


def check_receipt(receipt, sha: str, build: str, verify: str, exe: str, metis: str) -> None:
    if receipt != dict(build=build, verify=verify, sha=sha, metis=metis, exe=exe):
        raise ValueError("Verification does not cover this portable binary and package run")


def unpack(blob: bytes, digest: str, names: list[str]) -> list[bytes]:
    if "sha256:" + sha256(blob).hexdigest() != digest:
        raise ValueError("Actions artifact digest mismatch")
    # Read specific regular payloads only. Never expand artifact paths into the checkout.
    with ZipFile(BytesIO(blob)) as archive:
        for name in names:
            if archive.namelist().count(name) != 1 or archive.getinfo(name).file_size > 512 * 1024**2:
                raise ValueError(f"Unexpected artifact member: {name}")
        return [archive.read(name) for name in names]


def download(run_id: str, name: str, names: list[str]) -> list[bytes]:
    listing = json.loads(api(f"actions/runs/{run_id}/artifacts?per_page=100"))
    if listing["total_count"] != len(listing["artifacts"]):
        raise ValueError("Incomplete run artifact inventory")
    item, = (a for a in listing["artifacts"] if a["name"] == name)
    if item["expired"] or str(item["workflow_run"]["id"]) != run_id:
        raise ValueError("Stale or foreign artifact")
    print(f"Run {run_id}, {name} artifact {item['id']} {item['digest']}", flush=True)
    return unpack(api(f"actions/artifacts/{item['id']}/zip"), item["digest"], names)


def attribution(root: Path) -> bytes:
    models = root / "crates/ritk-snap/models"
    notice = (models / "README.md").read_bytes()
    for name in ("detection.onnx", "recognition.onnx"):
        digest = sha256((models / name).read_bytes()).hexdigest().encode()
        if not any(name.encode() in line and digest in line for line in notice.splitlines()):
            raise ValueError(f"Missing OCR attribution for {name}")
    return notice


def check_bundle(payload: bytes, version: str) -> None:
    with ZipFile(BytesIO(payload)) as bundle:
        prefix = "AsterSlice.app/Contents/"
        plist = plistlib.loads(bundle.read(prefix + "Info.plist"))
        if (plist["CFBundleIdentifier"] != "org.ritk.snap"
                or plist["CFBundleShortVersionString"] != version
                or plist["CFBundleExecutable"] != "asterslice"
                or plist["NSHighResolutionCapable"] is not True
                or not bundle.getinfo(prefix + "MacOS/asterslice").file_size
                or not bundle.getinfo(prefix + "_CodeSignature/CodeResources").file_size):
            raise ValueError("Incorrect macOS payload")


def stage(version: str, sha: str, build: str, verify: str) -> None:
    ref = os.environ["GITHUB_REF"]
    preview_identity.check_ref(ref, version)
    branch = ref.removeprefix("refs/heads/")
    if (os.environ["GITHUB_REPOSITORY"] != REPO or not re.fullmatch("[0-9a-f]{40}", sha)
            or os.environ["GITHUB_SHA"] != sha or build == verify
            or not all(re.fullmatch("[1-9][0-9]*", run) for run in (build, verify))):
        raise ValueError("Invalid preview request")
    if json.loads(api(f"git/ref/heads/{branch}"))["object"]["sha"] != sha:
        raise ValueError("The release branch moved")
    if json.loads(api(f"compare/{sha}...main"))["merge_base_commit"]["sha"] != sha:
        raise ValueError("Release revision must be integrated on main")
    for run in (build, verify):
        check_run(json.loads(api(f"actions/runs/{run}")), run, sha, branch)

    # Derive the packager separately from the receipt under review.
    packages = tomllib.loads((ROOT / "Cargo.lock").read_text("utf-8"))["package"]
    web, = (p for p in packages if p["name"] == "metis-web")
    metis = web["source"].split("#")[-1]
    if preview_identity.validate(ROOT, metis) != version:
        raise ValueError("Desktop manifest and release version differ")
    inventory, exe = download(build, "ritk-snap-package", ["inventory.json", "app/asterslice.exe"])
    portable = json.loads(inventory)
    record, = portable["files"]
    digest = sha256(exe).hexdigest()
    if (portable["application"]["id"] != "org.ritk.snap"
            or portable["application"]["version"] != version or portable["application"]["resources"]
            or record["destination"] != "asterslice.exe" or record["sha256"] != digest
            or record["bytes"] != len(exe)):
        raise ValueError("Portable executable differs from its package inventory")
    receipt, = download(verify, "portable-windows", ["verified.json"])
    check_receipt(json.loads(receipt), sha, build, verify, digest, metis)
    mac, = download(build, "asterslice-macos", ["macos-arm64.zip"])
    check_bundle(mac, version)
    assets = {"macOS-arm64.zip": mac, "Windows-x64.exe": exe, "OCR-Models.md": attribution(ROOT)}
    output = ROOT / "preview"
    output.mkdir()
    with (output / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as sums:
        for suffix, payload in assets.items():
            name = f"AsterSlice-{version}-{suffix}"
            (output / name).write_bytes(payload)
            print(f"{sha256(payload).hexdigest()}  {name}", file=sums)


if __name__ == "__main__":
    stage(os.environ["VERSION"], os.environ["REVISION"],
          os.environ["BUILD_RUN"], os.environ["VERIFY_RUN"])
