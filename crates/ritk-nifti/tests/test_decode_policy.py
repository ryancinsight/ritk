import unittest

from decode_policy import assess


class DecodePolicy(unittest.TestCase):
    def test_boundary(self):
        self.assertFalse(assess([100]*30, [115]*30)[1])

    def test_persistent(self):
        self.assertTrue(assess([100]*30, [116]*10 + [99]*10 + [116]*10)[1])

    def test_noise(self):
        self.assertFalse(assess([100]*30, [150]*10 + [100]*20)[1])
        self.assertFalse(assess([100]*30, [100, 150]*15)[1])
        self.assertFalse(assess([100]*30, [150, 100]*15)[1])

    def test_common_drift(self):
        self.assertFalse(assess([100, 200]*15, [101, 202]*15)[1])

    def test_invalid(self):
        for data in ([1]*29, [0]*30, [-1]*30):
            with self.assertRaises(ValueError):
                assess(data, [1]*30)


if __name__ == "__main__":
    unittest.main()
