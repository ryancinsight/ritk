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
