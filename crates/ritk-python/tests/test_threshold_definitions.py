"""Li's and Huang's thresholds against their definitions.

ITK is not the reference for these two. Its Huang calculator counts the voxels
of the lowest bin but leaves their intensity out of the class sums, and rounds
the class means to whole intensities. Its Li calculator rounds every iterate to
a whole intensity and stops within 0.5. Both shift the threshold by several bins
on ordinary images, and break down on images in [0, 1].

The references below follow the papers on ITK's 256-bin histogram:

* Huang & Wang (1995), Pattern Recognition 28(1), 41-51: the threshold with the
  smallest fuzzy entropy, by trying every bin.
* Li & Tam (1998), Pattern Recognition Letters 19(8), 771-776: the fixed point of
  the logarithmic mean of both class means, from the global mean.
"""

import numpy as np
import pytest

pytest.importorskip("SimpleITK")

import ritk  # noqa: E402
from _sitk_data import fetch  # noqa: E402

BINS = 256


def _histogram(values):
    """Counts and bin centres, with ITK's upper margin of a hundredth of a bin."""
    values = np.asarray(values, np.float64).ravel()
    low, high = values.min(), values.max()
    width = (high - low) * (1 + 1 / (100 * BINS)) / BINS
    index = np.minimum(((values - low) / width).astype(int), BINS - 1)
    centres = low + (np.arange(BINS) + 0.5) * width
    return np.bincount(index, minlength=BINS).astype(float), centres, width


def _huang(values):
    """Every minimiser: thresholds within a gap between bins split the image alike."""
    counts, centres, width = _histogram(values)
    bins = np.arange(BINS)
    span = BINS - 1  # The extreme bins always hold the minimum and the maximum.

    def fuzziness(part):
        mean = np.average(centres[part], weights=counts[part])
        nearest = np.floor((mean - centres[0]) / width + 0.5)
        membership = 1 / (1 + np.abs(bins[part] - nearest) / span)
        rest = 1 - membership
        entropy = -membership * np.log(membership)
        entropy -= rest * np.log(np.where(rest > 0, rest, 1))
        return entropy @ counts[part]

    total = np.array(
        [
            fuzziness(slice(None, t + 1)) + fuzziness(slice(t + 1, None))
            for t in range(BINS - 1)
        ]
    )
    return centres[:-1][total <= total.min() * (1 + 1e-9)], width


def _li(values):
    """The bin that holds the fixed point."""
    counts, centres, width = _histogram(values)
    shift = min(float(np.min(values)), 0.0)
    grey = centres - shift
    threshold = np.average(grey, weights=counts)
    for _ in range(1000):
        below = grey <= grey[int((threshold + shift - centres[0]) / width + 0.5)]
        low = np.average(grey[below], weights=counts[below])
        high = np.average(grey[~below], weights=counts[~below])
        previous, threshold = threshold, (high - low) / np.log(high / low)
        if abs(threshold - previous) <= 1e-6 * width * BINS:
            break
    return centres[[int((threshold + shift - centres[0]) / width + 0.5)]], width


METHODS = [
    ("huang", ritk.segmentation.huang_threshold, _huang),
    ("li", ritk.segmentation.li_threshold, _li),
]
METHOD_IDS = [case[0] for case in METHODS]


def _padded_ct():
    """Two fifths padding, soft tissue, and a tenth bone."""
    rng = np.random.default_rng(1995)
    parts = [np.full(6400, -1024.0), rng.normal(40, 12, 8000), rng.normal(700, 90, 1984)]
    return rng.permutation(np.concatenate(parts)).reshape(4, 64, 64).astype(np.float32)


def _two_classes():
    rng = np.random.default_rng(1998)
    parts = [rng.gamma(4.0, 9.0, 12000), rng.normal(160, 22, 4384)]
    return rng.permutation(np.concatenate(parts)).reshape(4, 64, 64).astype(np.float32)


def _check(threshold, image, reference, label):
    """The threshold is in the right bin, and the mask is what lies above it."""
    values = np.asarray(image.to_numpy())
    actual, mask = threshold(image)
    expected, width = reference(values)
    gap = np.abs(expected - actual).min()
    assert gap < 0.25 * width, f"{label}: {actual} is not in {expected}"
    assert np.array_equal(np.asarray(mask.to_numpy()) > 0.5, values >= actual), label


@pytest.mark.parametrize("scale", [1.0, 1 / 255, 1e-9], ids=["raw", "unit", "tiny"])
@pytest.mark.parametrize("phantom", [_padded_ct, _two_classes])
@pytest.mark.parametrize("name,threshold,reference", METHODS, ids=METHOD_IDS)
def test_threshold_follows_its_definition(name, threshold, reference, phantom, scale):
    values = phantom() * np.float32(scale)
    _check(threshold, ritk.Image(values), reference, name)


@pytest.mark.parametrize("image", ["cthead1-Float.mha", "RA-Short.nrrd"])
@pytest.mark.parametrize("name,threshold,reference", METHODS, ids=METHOD_IDS)
def test_threshold_follows_its_definition_on_real_images(name, threshold, reference, image):
    _check(threshold, ritk.io.read_image(fetch(image)), reference, f"{name} on {image}")
