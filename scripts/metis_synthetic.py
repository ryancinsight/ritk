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


def fusion_cells():
    """Display bytes derived directly from the stored samples and DICOM LINEAR.

    Rescale 2*x-20 and width 256 give 2*x+108-center. Reading order
    reverses the rows. The two source midplanes have centers 108 and 106.
    P1 x=12 intersects P2 depth 0 (center 107), shifted by two columns.
    The two +1 terms apply that window and round an odd byte sum up.
    """
    primary = [2 * (5 + 3*i) for i in range(24)]
    secondary = [2 * ((53 + 17*i) % 113 + 2) for i in range(24)]
    indices = (12, 13, 14, 15, 8, 9, 10, 11)
    return ([primary[i] for i in indices],
            [secondary[i] + 2 for i in indices],
            [(primary[i] + secondary[i-8+2] + 1 + 1) // 2
             if i % 4 < 2 else primary[i] for i in indices])


def check_comparison(image, windows, fused):
    if image.size != (1280, 800) and not (windows and image.size == (1028, 749)):
        raise ValueError(f"unqualified comparison viewport {image.size}")
    # Grid images are centered below a 28px header with 4px gutters.
    # Four 0.5mm columns and two 1.5mm rows give physical aspect 2:3.
    count = 3 if fused else 2
    cell = (image.width - 4*(count-1)) // count
    width = min(cell, (image.height-28) * 2/3)
    height = width * 3/2
    top = (image.height + 28 - height) / 2
    for pane, values in enumerate(fusion_cells()[:count], 1):
        left = (pane-1)*(cell+4) + (cell-width)/2
        for index, value in enumerate(values):
            row, col = divmod(index, 4)
            # Span each column up to its internal seams. Check the row
            # seam separately so the clinical labels stay outside the tiles.
            # Exclude one pixel at fractional edges with a center tie.
            x0 = int(left + col*width/4) + 1 if col else int(left + .35*width/4)
            x1 = int(left + (col+1)*width/4) - 1 if col < 3 else int(left + 3.65*width/4)
            middle = int(top + height/2)
            y0, y1 = (middle+1, middle+5) if row else (middle-5, middle-1)
            for box in [(x0, int(top+(row+.35)*height/2), x1, int(top+(row+.60)*height/2)),
                        (int(left+(col+.4)*width/4), y0, int(left+(col+.6)*width/4), y1)]:
                tile = image.crop(box)
                size = tile.width*tile.height
                if not size or tile.tobytes() != bytes((value, value, value, 255))*size:
                    raise ValueError(f"P{pane} cell {row},{col} at {box}: "
                                     f"expected opaque gray {value}, got {tile.getextrema()}")
    print(f"Verified {8*count} oriented comparison tiles across {count} panes")


def native(binary, root):
    def capture(source, name, *args):
        output = root / name
        if output.exists():
            raise ValueError("stale capture")
        process = subprocess.run([binary, source, "--metis-native", "--capture", output, *args],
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

    def comparison(uid, name, *args):
        return capture(root / "comparison", name, "--series-instance-uid", "2.25.181501",
                       "--compare-series-instance-uid", uid, *args)

    for name, args in [("sources.png", ()), ("fused.png", ("--fusion",))]:
        result, frame = comparison("2.25.181502", name, *args)
        if result.returncode:
            raise RuntimeError(result.stderr)
        check_comparison(decode(frame), windows=os.name == "nt", fused=bool(args))

    for uid, reason in [
            ("2.25.181501", "must differ from the primary series"),
            ("2.25.181503", "does not coincide"),
            ("2.25.181504", "frame of reference identifiers differ"),
            ("2.25.181505", "no overlapping samples"),
            ("2.25.181506", "explicit study and frame")]:
        bad, rejected = comparison(uid, f"invalid-{uid}.png", "--fusion")
        if bad.returncode == 0 or rejected.exists() or reason not in bad.stderr:
            raise ValueError(f"fusion {uid} was not explicitly rejected: {bad.stderr}")
        print(f"Rejected fusion {uid} ({reason})")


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
