"""Negative controls for capture verification."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metis_synthetic import compare, decode, MAX_PIXELS


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def png(width=1, raw=b"\0\x11\x22\x33\xff"):
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class Verification(unittest.TestCase):
    def test_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.png"
            path.write_bytes(png())
            self.assertEqual(decode(path).getpixel((0, 0)), (17, 34, 51, 255))
            for bad in (png(MAX_PIXELS + 1), png(0), png(raw=bytes(1000000)), png()[:-1],
                        png() + b"x", png()[:-1] + b"x", png(raw=b"\x05abcd")):
                with self.subTest(length=len(bad)), self.assertRaises((ValueError, OSError)):
                    path.write_bytes(bad)
                    decode(path)

    def test_nonblank_mutations(self):
        expected = Image.new("RGBA", (4, 2), (10, 10, 10, 255))
        for pixel in ((11, 10, 10, 255), (10, 10, 10, 254)):
            wrong = expected.copy()
            wrong.putpixel((3, 1), pixel)
            with self.assertRaises(ValueError):
                compare(wrong, expected, "changed channel")

    def test_windows_client(self):
        from metis_pixels import native_reference
        from metis_synthetic import check_native_frame
        # Independently recompose all three panes using the original reference.
        full = native_reference()
        client = Image.new("RGBA", (1028, 749), "black")
        for source, target in [(0, 0), (428, 344), (856, 688)]:
            pane = full.crop((source, 0, source+424, 800))
            client.paste(pane.resize((340, 642), Image.Resampling.NEAREST), (target, 54))
        check_native_frame(client, windows=True)
        with self.assertRaises(ValueError):
            check_native_frame(client, windows=False)
        with self.assertRaises(ValueError):
            check_native_frame(client.crop((0, 0, 1027, 749)), windows=True)
        client.putpixel((42, 500), (0, 0, 0, 255))
        with self.assertRaises(ValueError):
            check_native_frame(client, windows=True)

    def test_oriented_planes(self):
        from metis_pixels import check_frame, native_reference
        rects = [(0, 82, 424, 636), (428, 400-212/3, 424, 424/3), (856, 294, 424, 212)]
        frame = native_reference()
        check_frame(frame, rects)
        self.assertEqual(frame.getpixel((53, 560)), (179, 179, 179, 255))
        self.assertEqual(frame.getpixel((53, 241)), (230, 230, 230, 255))
        for wrong in (frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
                      Image.new("RGBA", frame.size, "white"), Image.new("RGBA", frame.size, "black")):
            with self.assertRaises(ValueError):
                check_frame(wrong, rects)
        with self.assertRaises(ValueError):
            check_frame(frame, [(0, 0, 424, 424), *rects[1:]])

    def test_fusion_reference_and_one_byte_mutations(self):
        from metis_synthetic import check_comparison
        # Hand-computed bytes in reading order. In the third panel the left
        # pair of columns blends two different planes, the right pair has no
        # secondary coverage. The first blended sample rounds 85.5 up to 86.
        cells = [
            [82, 88, 94, 100, 58, 64, 70, 76],
            [68, 102, 136, 170, 158, 192, 226, 34],
            [86, 106, 94, 100, 119, 139, 70, 76],
        ]
        for size, pane, origin in [((1280, 800), (424, 636), 96),
                                   ((1028, 749), (340, 510), 134)]:
            windows = size == (1028, 749)
            frame = Image.new("RGBA", size, "black")
            for index, values in enumerate(cells):
                image = Image.new("L", (4, 2))
                image.putdata(values)
                frame.paste(image.resize(pane, Image.Resampling.NEAREST).convert("RGBA"),
                            (index * (pane[0] + 4), origin))
            check_comparison(frame, windows, fused=True)
            for panel in range(3):
                for col in range(4):
                    with self.subTest(size=size, panel=panel, col=col):
                        pixel = (panel * (pane[0] + 4) + (2 * col + 1) * pane[0] // 8,
                                 origin + pane[1] // 4)
                        wrong = frame.copy()
                        r, g, b, a = wrong.getpixel(pixel)
                        wrong.putpixel(pixel, (r - 1, g, b, a))
                        with self.assertRaises(ValueError):
                            check_comparison(wrong, windows, fused=True)
            with self.assertRaises(ValueError):
                check_comparison(frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
                                 windows, fused=True)
