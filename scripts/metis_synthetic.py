"""Check independent synthetic DICOM oracles and actual Métis host captures."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

from PIL import Image
from metis_pixels import check_frame, ASPECTS

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "docs/manual/images"
MAX_PIXELS = 16 * 1024 * 1024
MAX_BYTES = 4 * MAX_PIXELS + 1024 * 1024
PLANES = ("depth", "row", "column", "color-depth", "color-row", "color-column",
          "grayscale", "fusion", "orientation")


def decode(path):
    """Validate the RGB(A) capture subset before allocating the decoded image."""
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"invalid signature or file size: {path}")
    pos = 8
    compressed = bytearray()
    while True:
        if pos + 12 > len(data):
            raise ValueError("missing or truncated chunk")
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data) or zlib.crc32(data[pos+4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("bad PNG length or CRC")
        payload = data[pos+8:end]
        if pos == 8:
            if tag != b"IHDR" or length != 13:
                raise ValueError("missing header")
            w, h, bits, color, method, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if not 0 < w*h <= MAX_PIXELS or bits != 8 or color not in (2, 6) or any((method, filtering, interlace)):
                raise ValueError("unsupported capture dimensions or encoding")
        elif tag == b"IDAT":
            compressed.extend(payload)
        elif tag == b"IEND":
            if length or end + 4 != len(data):
                raise ValueError("invalid end of PNG")
            break
        elif tag not in (b"sRGB", b"gAMA", b"cHRM", b"pHYs"):
            raise ValueError(f"unexpected capture chunk {tag!r}")
        pos = end + 4
    expected = (1 + w * (4 if color == 6 else 3)) * h
    inflater = zlib.decompressobj()
    if (len(inflater.decompress(compressed, expected + 1)) != expected
            or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail):
        raise ValueError("incorrect decompressed raster length")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        return image.convert("RGBA")


def compare(actual, expected, label):
    if actual.size != expected.size or actual.tobytes() != expected.tobytes():
        raise ValueError(f"{label}: decoded RGBA mismatch, {actual.size} vs {expected.size}")
    print(label, actual.size, hashlib.sha256(actual.tobytes()).hexdigest())


def planes(root):
    for name in PLANES:
        image = decode(root / f"{name}.png")
        if max(image.size) > 4:
            raise ValueError("oversized synthetic plane")
        grid = image.resize((image.width * 64, image.height * 64), Image.Resampling.NEAREST)
        compare(grid, decode(GOLDEN / f"dicom-{name}.png"), name)


def check_native_frame(image, windows):
    # The hidden Win32 window can be clamped by the desktop work area.
    # Only accept independently qualified client sizes, never scale a PNG.
    if image.size == (1280, 800):
        panel, center = 424, 400
    elif windows and image.size == (1028, 749):
        panel, center = 340, 374.5
    else:
        raise ValueError(f"unqualified native viewport {image.size}")
    print("native viewport", image.size)
    check_frame(image, [((panel+4)*i, center-panel/(2*a), panel, panel/a)
                        for i, a in enumerate(ASPECTS)])


def native(binary, root):
    def capture(source, name):
        output = root / name
        if output.exists():
            raise ValueError("stale capture")
        process = subprocess.run([binary, source, "--metis-native", "--capture", output],
                                 capture_output=True, text=True, timeout=60)
        return process, output

    result, frame = capture(root / "study", "native.png")
    if result.returncode:
        raise RuntimeError(result.stderr)
    image = decode(frame)
    check_native_frame(image, windows=os.name == "nt")
    print("native RGBA sha256", hashlib.sha256(image.tobytes()).hexdigest())
    bad, rejected = capture(root / "absent.dcm", "invalid.png")
    if bad.returncode == 0 or rejected.exists() or "open initial RITK study" not in bad.stderr:
        raise ValueError(f"missing study was not explicitly rejected: {bad.stderr}")


def generate(root):
    subprocess.run(["cargo", "test", "--locked", "-p", "ritk-snap", "--lib",
                    "synthetic::synthetic_metis_study", "--", "--exact"], cwd=ROOT,
                   env=dict(os.environ, RITK_SYNTHETIC_OUTPUT=str(root)), check=True)
    if len(list((root / "study").glob("*.dcm"))) != 3:
        raise ValueError("fixture test missing or incomplete")
    planes(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new output directory to retain")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", type=Path)
    mode.add_argument("--planes", action="store_true")
    mode.add_argument("--browser", help="served Métis workstation URL")
    mode.add_argument("--bundle", type=Path, help="CI bundle with Métis StaticServer on PYTHONPATH")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = args.output.resolve() if args.output else Path(tmp) / "run"
        if root.exists():
            parser.error("output directory must be new")
        root.parent.mkdir(parents=True, exist_ok=True)
        generate(root)
        if args.native:
            native(args.native.resolve(strict=True), root)
        if args.bundle:
            from browser_protocol import StaticServer
            from metis_synthetic_browser import capture
            with StaticServer(args.bundle.resolve(strict=True)) as origin:
                capture(origin, root, decode)
        if args.browser:
            from metis_synthetic_browser import capture
            capture(args.browser, root, decode)


if __name__ == "__main__":
    main()
