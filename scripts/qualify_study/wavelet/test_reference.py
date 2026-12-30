"""Exercise the complete mathematical path and its rejection boundaries."""

import json
import math
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import fmpq_poly as P

from .reference.field import Q, exact, resolve
from .reference.synthesis import reconstruct
from .reference.verify import compare_frame


class ReferenceTests(unittest.TestCase):
    def test_signed_ties_and_neighbors(self):
        for i in (-32768, -2049, -2, -1, 0, 1, 2, 2047, 32766):
            tie = Fraction(2 * i + 1, 2)
            for x in (
                math.nextafter(tie, -math.inf),
                tie,
                math.nextafter(tie, math.inf),
            ):
                value = Fraction(x)
                self.assertEqual(
                    resolve(P([Q(value.numerator, value.denominator)])),
                    (round(value), value == tie),
                )
        for sign, expected in [(1, 0), (-1, 1)]:
            self.assertEqual(resolve(P([Q(1, 2), Q(sign, 2**100)])), (expected, False))

    def test_exact_synthesis_and_bounds(self):
        # A constant low band and vanishing high bands give the same
        # constant after each level (unit DC gain including reflection).
        for c in (-32768, -123, 32767):
            coeff = np.zeros((512, 512))
            coeff[:16, :16] = c
            words, ties, radius = reconstruct(coeff)
            self.assertTrue(np.all(words == c))
            self.assertFalse(ties)
            self.assertGreater(radius, 0)
        coeff[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            reconstruct(coeff)

    def test_decoder_order_and_ties(self):
        target = np.array([[-1, 1, 2, -2]], dtype="<i2")
        native = np.array([[-1, 2, 2, -1]], dtype="<i2")
        split = np.array([[-2, 1, 3, -1]], dtype="<i2")
        self.assertEqual(
            compare_frame(target, {(0, 2)}, native, split),
            {
                "ritk_closer": 1,
                "openjpeg_closer": 1,
                "disputed_ties": 1,
                "all_ties": 1,
                "agree_off_target": 1,
                "ritk_off_target": 2,
                "openjpeg_off_target": 3,
            },
        )
        native[0, 1] = 3
        with self.assertRaises(ValueError):
            compare_frame(target, {(0, 2)}, native, split)

    def test_detail_and_mirrored_edges(self):
        # An asymmetric detail pattern separates the horizontal and vertical
        # gain and catches a transpose or an endpoint copied instead of reflected.
        y, x = np.indices((512, 512))
        coeff = ((3 * x + 17 * y + x * y) % 61 - 30) / 8
        baseline = coeff.copy()
        words, ties, _ = reconstruct(coeff)
        self.assertTrue(np.array_equal(coeff, baseline))
        self.assertFalse(np.array_equal(words, words.T))
        for loc in [(0, 0), (0, 511), (511, 0), (511, 511), (255, 256), (256, 255)]:
            self.assertEqual(
                (int(words[loc]), loc in ties), resolve(exact(coeff, *loc))
            )

    def test_rejects_invalid_coefficients(self):
        for bad in [
            np.zeros((512, 512), dtype=np.float32),
            np.zeros((511, 512)),
            np.full((512, 512), 2.0**-28),
        ]:
            with self.assertRaises(ValueError):
                reconstruct(bad)
        coeff = np.zeros((512, 512))
        coeff[:16, :16] = 32768
        with self.assertRaises(ArithmeticError):
            reconstruct(coeff)

    def test_complete_reference_matrix(self):
        pins = json.loads(Path(__file__).with_name("windows.json").read_text())
        found = {
            name: case["images"] for name, case in pins.items() if "reference" in case
        }
        self.assertEqual(
            found,
            {
                f"{mod}-{mode}": n
                for mod, n in [("CT", 409), ("MR", 94)]
                for mode in ("j2k-lossy", "j2k-detail")
            },
        )
