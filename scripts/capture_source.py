"""Bind a manual capture to its exact RITK source and public fixture."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

from PIL import Image


FIXTURE_PATH = PurePosixPath("test_data/2_head_mri_t2/DICOM")
FIXTURE_IMAGES = 94
GIT_TIMEOUT_SECONDS = 30
CAPTURE_TIMEOUT_SECONDS = 600
OUTPUT_BYTE_LIMIT = 16 * 1024 * 1024
FRAME_SIZE = (1280, 800)
CAPTURE_RECORD_VERSION = 1
EXECUTION_IDENTITY_KEYS = frozenset({
    "toolchain", "cargo_config", "environment", "atlas_config", "atlas_runtime",
})
ATLAS_RUNTIME_FILES = (
    "process_tree.py", "windows_process.py", "darwin_process.py", "atlas_build_source.py",
)
CAPTURE_FRAME_STEMS = (
    "dicom-native-slices",
    "dicom-native-calibration",
    "dicom-native-annotations",
    "dicom-native-length-edit",
)


class CaptureSourceError(RuntimeError):
    """Report capture provenance that cannot be established."""


def checked_version(runner, command: list[str], cwd: Path, environment: dict[str, str]) -> str:
    result = runner.run(
        command, cwd=cwd, env=environment, timeout=30,
        stdout_limit=64 * 1024, stderr_limit=64 * 1024,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or b"").decode("utf-8", errors="replace").strip()
        raise CaptureSourceError(f"{' '.join(command)} failed: {detail}")
    return (result.stdout or b"").decode("utf-8", errors="strict").strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decoded_rgba(data: bytes, name: str, expected_format: str) -> tuple[tuple[int, int], bytes]:
    """Decode one manual frame after enforcing its format and dimensions."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != expected_format:
                raise CaptureSourceError(
                    f"{name} is {image.format or 'untyped'}, not {expected_format}"
                )
            if image.size != FRAME_SIZE:
                raise CaptureSourceError(f"image has wrong dimensions: {name}")
            image.load()
            return image.size, image.convert("RGBA").tobytes()
    except (OSError, Image.DecompressionBombError) as error:
        raise CaptureSourceError(f"cannot decode image: {name}") from error


def file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes())
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def capture_frames(
    capture_root: Path,
) -> tuple[tuple[str, bytes, tuple[int, int], bytes], ...]:
    paths = {
        path.relative_to(capture_root).as_posix(): path
        for path in sorted(capture_root.rglob("*")) if path.is_file()
    }
    names = tuple(f"{stem}.png" for stem in CAPTURE_FRAME_STEMS)
    if set(paths) != set(names):
        raise CaptureSourceError("capture output set is incomplete")
    frames = []
    for name in names:
        data = paths[name].read_bytes()
        size, pixels = decoded_rgba(data, name, "PNG")
        frames.append((name, data, size, pixels))
    return tuple(frames)


def capture_hashes(capture_root: Path) -> dict[str, str]:
    return {name: sha256(data) for name, data, _, _ in capture_frames(capture_root)}


def capture_admission(exit_code: int | None, errors: list[str]) -> dict:
    observed = list(errors)
    if exit_code is None:
        observed.insert(0, "capture process did not report an exit status")
    elif exit_code != 0:
        observed.insert(0, f"capture process exited with status {exit_code}")
    status = "accepted" if exit_code == 0 and not observed else "rejected"
    return {"status": status, "errors": observed}


def _atlas_module(scripts: Path, name: str):
    path = scripts / f"{name}.py"
    if not path.is_file():
        raise CaptureSourceError(f"Atlas runtime is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CaptureSourceError(f"cannot load Atlas runtime: {path}")
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def load_process_tree(scripts: Path):
    """Load the bounded Atlas runner and its platform adapters from one directory."""
    loaded = None
    for name in ("darwin_process", "windows_process", "process_tree"):
        loaded = _atlas_module(scripts, name)
    return loaded


def atlas_process_tree(atlas_root: Path):
    """Load the exact bounded runner from an explicit Atlas checkout."""
    return load_process_tree(atlas_root.resolve() / "scripts")


def atlas_build_source(atlas_root: Path):
    """Load Atlas build-source helpers from the explicit checkout."""
    scripts = atlas_root.resolve() / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        return _atlas_module(scripts, "atlas_build_source")
    finally:
        sys.path.pop(0)


def git(runner, repository: Path, *arguments: str):
    result = runner.run(
        ["git", "--no-replace-objects", "-C", str(repository), *arguments],
        timeout=GIT_TIMEOUT_SECONDS,
    )
    stdout = result.stdout.decode("utf-8")
    stderr = result.stderr.decode("utf-8")
    if result.returncode != 0:
        detail = stderr.strip() or stdout.strip()
        raise CaptureSourceError(f"git {' '.join(arguments)} failed: {detail}")
    return subprocess.CompletedProcess(result.args, result.returncode, stdout, stderr)


def is_capture_input(path: PurePosixPath) -> bool:
    return (
        (len(path.parts) > 1 and path.parts[0] == "crates" and path.suffix == ".rs")
        or path.name == "Cargo.toml"
        or path.as_posix() in {"Cargo.lock", "rust-toolchain.toml"}
    )


def source_files(source_root: Path) -> dict[str, Path]:
    files = {}
    for path in source_root.rglob("*"):
        relative = PurePosixPath(path.relative_to(source_root).as_posix())
        if path.is_file() and is_capture_input(relative):
            files[relative.as_posix()] = path
    return files


def execution_records_match(before: object, after: object) -> bool:
    """Compare complete producer identity records without JSON coercion."""
    if type(before) is not dict or type(after) is not dict:
        return False
    if set(before) != EXECUTION_IDENTITY_KEYS or set(after) != EXECUTION_IDENTITY_KEYS:
        return False
    scalar_keys = EXECUTION_IDENTITY_KEYS - {"atlas_runtime"}
    if any(type(before[key]) is not str or not before[key] for key in scalar_keys):
        return False
    runtime_before, runtime_after = before["atlas_runtime"], after["atlas_runtime"]
    if type(runtime_before) is not dict or type(runtime_after) is not dict:
        return False
    runtime_files = set(ATLAS_RUNTIME_FILES)
    if set(runtime_before) != runtime_files or set(runtime_after) != runtime_files:
        return False
    if any(type(runtime_before[key]) is not str or not runtime_before[key]
           for key in ATLAS_RUNTIME_FILES):
        return False
    return before == after


def capture_execution_identity(builder, atlas_root: Path, neutral: Path, config: Path,
                               environment: dict[str, str], command: list[str]) -> dict:
    config_arguments = (str(config),)
    identity = {
        "toolchain": builder.toolchain_identity(
            neutral, environment, config_arguments, command
        ),
        "cargo_config": builder.cargo_config_digest(
            neutral, config_arguments, environment
        ),
        "environment": builder.environment_digest(environment),
        "atlas_config": sha256((atlas_root / ".cargo/config.toml").read_bytes()),
        "atlas_runtime": {
            name: sha256((atlas_root / "scripts" / name).read_bytes())
            for name in ATLAS_RUNTIME_FILES
        },
    }
    if not execution_records_match(identity, identity):
        raise CaptureSourceError("capture execution identity is incomplete")
    return identity


def load_stage(record_bytes: bytes, capture_root: Path) -> tuple[
    dict, dict[str, str], tuple[tuple[str, bytes, tuple[int, int], bytes], ...]
]:
    try:
        records = json.loads(record_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CaptureSourceError("capture record is not valid UTF-8 JSON") from error
    if not isinstance(records, list):
        raise CaptureSourceError("capture record must contain a JSON array")
    matching = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("environment"), dict):
            continue
        recorded_root = record["environment"].get("RITK_MANUAL_CAPTURE_DIR")
        if isinstance(recorded_root, str) and Path(recorded_root).resolve() == capture_root.resolve():
            matching.append(record)
    if not matching:
        raise CaptureSourceError("capture record has no stage for the capture root")
    stage = matching[-1]
    if type(stage.get("version")) is not int or stage["version"] != CAPTURE_RECORD_VERSION:
        raise CaptureSourceError("capture record version is unsupported")
    if type(stage.get("exit")) is not int or stage["exit"] != 0:
        raise CaptureSourceError("capture stage did not complete successfully")
    admission = stage.get("admission")
    if admission != {"status": "accepted", "errors": []}:
        raise CaptureSourceError("capture stage was not admitted")
    command = stage.get("argv")
    if not isinstance(command, list) or not command or not all(isinstance(value, str) and value for value in command):
        raise CaptureSourceError("capture stage has no command argument record")
    before, after = stage.get("source_before"), stage.get("source_after")
    if not isinstance(before, dict) or not before or before != after:
        raise CaptureSourceError("capture source hashes are missing or changed during capture")
    dataset_before, dataset_after = stage.get("dataset_before"), stage.get("dataset_after")
    if not isinstance(dataset_before, dict) or not dataset_before or dataset_before != dataset_after:
        raise CaptureSourceError("capture dataset hashes are missing or changed during capture")
    execution_before, execution_after = stage.get("execution_before"), stage.get("execution_after")
    if not execution_records_match(execution_before, execution_after):
        raise CaptureSourceError("capture execution inputs are missing or changed during capture")
    recorded_frames = stage.get("capture_files")
    expected_frames = {f"{stem}.png" for stem in CAPTURE_FRAME_STEMS}
    if (type(recorded_frames) is not dict or set(recorded_frames) != expected_frames
            or any(type(value) is not str for value in recorded_frames.values())):
        raise CaptureSourceError("capture frame hashes are missing or malformed")
    frames = capture_frames(capture_root)
    actual_frames = {name: sha256(data) for name, data, _, _ in frames}
    if actual_frames != recorded_frames:
        raise CaptureSourceError("capture frames differ from the capture record")
    return stage, before, frames


def verify_source(source_root: Path, expected: dict[str, str]) -> None:
    actual = source_files(source_root)
    if set(actual) != set(expected):
        raise CaptureSourceError("capture source coverage differs from the source tree")
    for name, path in actual.items():
        if sha256(path.read_bytes()) != expected[name]:
            raise CaptureSourceError(f"source changed after capture: {name}")


def base_inputs(runner, repository: Path, revision: str) -> dict[str, str]:
    listing = git(runner, repository, "ls-tree", "-r", "--name-only", revision).stdout.splitlines()
    names = [name for name in listing if is_capture_input(PurePosixPath(name))]
    request = "".join(f"{revision}:{name}\n" for name in names).encode()
    result = runner.run(
        ["git", "--no-replace-objects", "-C", str(repository), "cat-file", "--batch"],
        input=request,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise CaptureSourceError(
            f"git cat-file --batch failed: {result.stderr.decode('utf-8').strip()}"
        )
    stream = memoryview(result.stdout)
    digests = {}
    offset = 0
    for name in names:
        line_end = result.stdout.find(b"\n", offset)
        header = bytes(stream[offset:line_end]).split()
        if line_end < 0 or len(header) != 3 or header[1] != b"blob":
            raise CaptureSourceError(f"git returned no blob for base input: {name}")
        offset = line_end + 1
        size = int(header[2])
        data = bytes(stream[offset:offset + size])
        offset += size
        if len(data) != size or bytes(stream[offset:offset + 1]) != b"\n":
            raise CaptureSourceError(f"git returned a truncated base input: {name}")
        offset += 1
        digests[name] = sha256(data)
    if offset != len(stream):
        raise CaptureSourceError("git returned unexpected base input data")
    return digests


def resolve_base(runner, repository: Path, base_rev: str) -> str:
    base = git(runner, repository, "rev-parse", "--verify", f"{base_rev}^{{commit}}").stdout.strip()
    default = git(runner, repository, "rev-parse", "--verify", "refs/remotes/origin/HEAD^{commit}").stdout.strip()
    if git(runner, repository, "merge-base", base, default).stdout.strip() != base:
        raise CaptureSourceError("base revision is not an ancestor of fetched origin/HEAD")
    return base


def source_overrides(runner, repository: Path, base: str, captured: dict[str, str]) -> dict:
    baseline = base_inputs(runner, repository, base)
    return {
        path: {"base_sha256": baseline.get(path), "capture_sha256": captured.get(path)}
        for path in sorted(baseline.keys() | captured.keys())
        if baseline.get(path) != captured.get(path)
    }


def verify_fixture(repository: Path, fixture: object, study: object) -> None:
    expected = {"path": FIXTURE_PATH.as_posix(), "dicom_images": FIXTURE_IMAGES}
    fixture_path = repository.joinpath(*FIXTURE_PATH.parts).resolve()
    if fixture != expected:
        raise CaptureSourceError("manual metadata does not declare the public MRI fixture")
    if not isinstance(study, str) or Path(study).resolve() != fixture_path:
        raise CaptureSourceError("capture study is not the public MRI fixture")
    images = [path for path in fixture_path.rglob("*") if path.is_file() and path.suffix.lower() == ".dcm"]
    if len(images) != FIXTURE_IMAGES:
        raise CaptureSourceError("public MRI fixture does not contain 94 .dcm files")


def fixture_hashes(repository: Path) -> dict[str, str]:
    root = repository.joinpath(*FIXTURE_PATH.parts).resolve()
    return file_hashes(root)


def validate_capture_source(
    capture_root: Path,
    capture_record: Path,
    source_root: Path,
    repository: Path,
    atlas_root: Path,
    base_rev: str,
    fixture: object,
) -> dict:
    """Validate capture source, fixture, and Git baseline before image comparison."""
    record_bytes = capture_record.read_bytes()
    stage, captured, frames = load_stage(record_bytes, capture_root)
    verify_source(source_root, captured)
    verify_fixture(repository, fixture, stage["environment"].get("RITK_MANUAL_STUDY"))
    if fixture_hashes(repository) != stage["dataset_after"]:
        raise CaptureSourceError("capture dataset differs from the public MRI fixture")
    runner = atlas_process_tree(atlas_root)
    base = resolve_base(runner, repository, base_rev)
    return {
        "stage": stage,
        "base_revision": base,
        "source_overrides": source_overrides(runner, repository, base, captured),
        "capture_record_sha256": sha256(record_bytes),
        "source_map_sha256": sha256(
            json.dumps(captured, sort_keys=True, separators=(",", ":")).encode()
        ),
        "source_file_count": len(captured),
        "capture_frames": frames,
    }
