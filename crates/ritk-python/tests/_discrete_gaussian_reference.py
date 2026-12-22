"""Independent scaled-Bessel oracle for unit-spacing discrete Gaussian cases."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import ive


def unit_spacing_gaussian(samples, variance):
    """Apply a 99%-mass discrete kernel with replicated edge samples."""
    orders = np.arange(129)
    weights = ive(orders, variance)
    retained = weights[0] + 2.0 * np.cumsum(weights[1:])
    radii = np.flatnonzero(retained >= 0.99)
    assert radii.size, "reference variance must reach 99% mass within radius 128"
    radius = int(radii[0]) + 1
    kernel = np.r_[weights[radius:0:-1], weights[: radius + 1]]
    kernel /= kernel.sum()
    result = np.asarray(samples, dtype=np.float64)
    for axis in range(result.ndim):
        result = convolve1d(result, kernel, axis=axis, mode="nearest")
    return result
