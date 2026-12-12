"""Compare verified standalone AsterSlice capture artifacts across native hosts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import capture_source  # noqa: E402


PLATFORMS = ("linux", "macos", "windows")


def pixel_difference(reference: Image.Image, candidate: Image.Image) -> tuple[dict, Image.Image]:
    """Count affected pixels using every RGBA channel, including alpha."""
    if reference.mode != "RGBA" or candidate.mode != "RGBA" or reference.size != candidate.size:
        raise capture_source.CaptureSourceError("incompatible decoded comparison frames")
    delta = ImageChops.difference(reference, candidate)
    red, green, blue, alpha = delta.split()
    maximum = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
    count = reference.width * reference.height - maximum.histogram()[0]
    bounds = maximum.getbbox()
    return {
        "different_pixels": count,
        "max_absolute_rgba": [channel.getextrema()[1] for channel in (red, green, blue, alpha)],
        "bounds": list(bounds) if bounds else None,
    }, maximum


def load_capture(directory: Path) -> tuple[str, dict[str, Image.Image]]:
    record = json.loads((directory / "record.json").read_text("utf-8"))
    if (
        record.get("record_kind") != "standalone-qualification-v1"
        or record.get("publication_admission") is not False
        or record.get("qualification") != {"status": "accepted", "errors": []}
        or record.get("fixture") != "synthetic-CT"
        or not isinstance(record.get("source_before"), dict)
        or not record["source_before"]
        or record.get("source_before") != record.get("source_after")
        or type(record.get("exit")) is not int
        or record.get("exit") != 0
    ):
        raise capture_source.CaptureSourceError(f"unqualified capture: {directory.name}")
    frames = capture_source.capture_frames(directory / "frames")
    hashes = {name: capture_source.sha256(encoded) for name, encoded, _, _ in frames}
    if hashes != record.get("capture_files"):
        raise capture_source.CaptureSourceError(f"capture hash mismatch: {directory.name}")
    revision = record.get("compiler", {}).get("commit")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise capture_source.CaptureSourceError("capture has no exact commit identity")
    return revision, {
        name: Image.frombytes("RGBA", size, rgba) for name, _, size, rgba in frames
    }


def compare(root: Path, output: Path) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    captures = {
        platform: load_capture(root / f"asterslice-native-{platform}") for platform in PLATFORMS
    }
    revisions = {revision for revision, _ in captures.values()}
    if len(revisions) != 1:
        raise capture_source.CaptureSourceError("capture commit identities differ")
    report = {"revision": revisions.pop(), "reference": "linux", "frames": {}}
    accepted = True
    for stem in capture_source.CAPTURE_FRAME_STEMS:
        name = f"{stem}.png"
        # Use the original decoded pixels for comparison; only the contact
        # sheet is resized. Keep unscaled differences for inspection.
        sheet = Image.new("RGB", (640 * len(PLATFORMS), 426), "white")
        draw = ImageDraw.Draw(sheet)
        reference = captures["linux"][1][name]
        comparisons = {}
        for index, platform in enumerate(PLATFORMS):
            frame = captures[platform][1][name]
            preview = frame.convert("RGB").resize((640, 400), Image.Resampling.LANCZOS)
            sheet.paste(preview, (640 * index, 26))
            draw.text((640 * index + 8, 6), platform, fill="black")
            if platform == "linux":
                continue
            metrics, difference = pixel_difference(reference, frame)
            comparisons[platform] = metrics
            if metrics["different_pixels"]:
                accepted = False
                difference.save(output / f"{stem}-{platform}-difference.png")
        sheet.save(output / f"{stem}-contact.png")
        report["frames"][name] = comparisons
    report["accepted"] = accepted
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return accepted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        return 0 if compare(args.root, args.output) else 1
    except (capture_source.CaptureSourceError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
