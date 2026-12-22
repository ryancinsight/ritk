"""Pure NumPy parity for Tyche-backed RITK information bindings."""

import math

import numpy as np
import pytest
import ritk
from ritk.metrics import compute_entropy, compute_joint_entropy, compute_mutual_information


def test_hard_information_equal_width_and_nonfinite():
    """Independent NumPy counts pin the final interval and runtime errors."""
    arr = np.array([0., .24, .26, .49, .51, .74, .76, 1.], dtype=np.float32).reshape(2, 2, 2)
    counts, _ = np.histogram(arr, bins=4, range=(0., 1.))
    assert counts.tolist() == [2, 2, 2, 2]
    image = ritk.Image(arr)
    assert compute_entropy(image, num_bins=4) == pytest.approx(math.log(4), abs=1e-12)
    assert compute_joint_entropy(image, image, num_bins=4) == pytest.approx(math.log(4), abs=1e-12)
    assert compute_mutual_information(
        image, image, num_bins=4, variant="standard"
    ) == pytest.approx(math.log(4), abs=1e-12)
    arr = arr.copy()
    arr[0, 0, 1] = np.nan
    bad = ritk.Image(arr)
    with pytest.raises(RuntimeError, match="nonfinite"):
        compute_entropy(bad, num_bins=4)
    with pytest.raises(RuntimeError, match="nonfinite"):
        compute_joint_entropy(image, bad, num_bins=4)


def test_mutual_information_minimum_bins_per_variant():
    """Mattes needs ITK's 2 + 2 padding bins plus one; hard bins need 2."""
    arr = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    image = ritk.Image(arr)
    with pytest.raises(ValueError, match="num_bins must be >= 5"):
        compute_mutual_information(image, image, num_bins=4, variant="mattes")
    # Five bins leave one interior bin, so every fixed sample shares it: MI = 0.
    assert compute_mutual_information(
        image, image, num_bins=5, variant="mattes"
    ) == pytest.approx(0.0, abs=1e-12)
    for variant in ("standard", "normalized"):
        with pytest.raises(ValueError, match="num_bins must be >= 2"):
            compute_mutual_information(image, image, num_bins=1, variant=variant)
        assert compute_mutual_information(image, image, num_bins=4, variant=variant) > 0.0
