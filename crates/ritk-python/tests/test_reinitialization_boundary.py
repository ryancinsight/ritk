"""SimpleITK full-band propagation assigns exact samples to the inside."""

import numpy as np
import pytest
import SimpleITK as sitk

import ritk


@pytest.mark.parametrize("level", [0.0, 3.5])
@pytest.mark.parametrize(
    "samples, expected",
    [
        # The only strict crossing is x=5.5. The zero at x=2 seeds the
        # inside only, so x=3 is 2.5 units from its outside trial point.
        ([-2, -1, 0, 1, 2, 1, -1], [-2, -1, -0.0, 2.5, 1.5, 0.5, -0.5]),
        # Without a strict cut the positive side has no ITK trial point.
        ([-2, -1, 0, 1, 2], [-2, -1, -0.0, np.finfo("f").max / 2, np.finfo("f").max / 2]),
        ([-1, 1, 1, 0, 1, 2], [-0.5, 0.5, 1.5, -0.0, 3.5, 4.5]),
    ],
)
def test_reinitialize_level_set_exact_sample_ownership(level, samples, expected):
    field = np.array([[samples]], dtype=np.float32) + level
    reference = sitk.GetArrayFromImage(
        sitk.ReinitializeLevelSet(sitk.GetImageFromArray(field), level)
    )
    actual = ritk.filter.reinitialize_level_set(ritk.Image(field), level).to_numpy()
    # Integer and half-integer times and the full-band limit are exact.
    np.testing.assert_array_equal(reference, np.array([[expected]], dtype=np.float32))
    np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(reference))
