"""Check decoded comparison metrics without depending on real platform captures."""

import unittest

from PIL import Image
from scripts.compare_manual_capture_frames import pixel_difference


class CaptureDifferenceTests(unittest.TestCase):
    def test_counts_union_of_rgba_changes_and_reports_bounds(self):
        reference = Image.new("RGBA", (2, 2), (11, 22, 33, 255))
        changed = reference.copy()
        changed.putpixel((1, 0), (14, 22, 30, 255))
        changed.putpixel((0, 1), (11, 22, 33, 250))
        metrics, delta = pixel_difference(reference, changed)
        self.assertEqual(metrics["different_pixels"], 2)
        self.assertEqual(metrics["max_absolute_rgba"], [3, 0, 3, 5])
        self.assertEqual(metrics["bounds"], [0, 0, 2, 2])
        self.assertEqual(delta.tobytes(), bytes([0, 3, 5, 0]))

    def test_identical_decoded_pixels_are_exact(self):
        image = Image.new("RGBA", (2, 2), (9, 8, 7, 0))
        metrics, _ = pixel_difference(image, image.copy())
        self.assertEqual(metrics, {
            "different_pixels": 0, "max_absolute_rgba": [0, 0, 0, 0], "bounds": None,
        })


if __name__ == "__main__":
    unittest.main()
