"""Independent numerical boundaries for the screen and ROI oracle."""

import unittest

import numpy as np

from verify import nearest


class FieldBoundary(unittest.TestCase):
    def test_half_a_texel_and_adjacent_values(self):
        # The measured RIDER-C row and column at -350 mm map exactly
        # to -0.5 on PET. The lower support boundary excludes both.
        lower = (-350 - (-347.265625)) / 5.46875
        self.assertEqual(lower, -0.5)
        ties = np.array([lower, 0.5, 127.5])
        np.testing.assert_array_equal(nearest(np.nextafter(ties, -np.inf)), [-1, 0, 127])
        np.testing.assert_array_equal(nearest(ties), [-1, 1, 128])
        np.testing.assert_array_equal(nearest(np.nextafter(ties, np.inf)), [0, 1, 128])


if __name__ == "__main__":
    unittest.main()
