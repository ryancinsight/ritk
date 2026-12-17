"""User-supplied Gaussian sigma and variance are validated at the boundary (#1531).

A zero, negative or NaN sigma used to reach ``GaussianSigma::new_unchecked``;
release builds then skipped smoothing and returned the input as if it had
been filtered. ``discrete_gaussian(variance=0)`` panicked instead of applying
ITK's one-tap identity kernel.
"""

import math

import numpy as np
import pytest
import ritk


def _image() -> ritk.Image:
    values = np.zeros((5, 5, 5), dtype=np.float32)
    values[2, 2, 2] = 1.0
    return ritk.Image(values)


@pytest.mark.parametrize("sigma", [0.0, -2.0, math.nan, math.inf])
def test_gaussian_family_rejects_invalid_sigma(sigma: float) -> None:
    image = _image()
    with pytest.raises(ValueError, match="Gaussian sigma must be finite and > 0"):
        ritk.filter.gaussian_filter(image, sigma)
    with pytest.raises(ValueError, match="Gaussian sigma must be finite and > 0"):
        ritk.filter.laplacian_of_gaussian(image, sigma)


@pytest.mark.parametrize("variance", [-1.0, math.nan])
def test_discrete_gaussian_rejects_invalid_variance(variance: float) -> None:
    with pytest.raises(ValueError, match="variance must be finite and >= 0"):
        ritk.filter.discrete_gaussian(_image(), variance)


def test_discrete_gaussian_zero_variance_is_identity() -> None:
    image = _image()
    result = ritk.filter.discrete_gaussian(image, 0.0)
    np.testing.assert_array_equal(result.to_numpy(), image.to_numpy())
