"""Keep the mathematical reference independent of the export equality gate."""

import hashlib
from collections import Counter

import numpy as np

from .quantization import frames
from .synthesis import reconstruct


def compare_frame(target, ties, native, split):
    for decoded in (native, split):
        if decoded.shape != target.shape or decoded.dtype != target.dtype:
            raise ValueError("reference layout mismatch")
        if np.abs(decoded.astype(np.int32) - target).max() > 1:
            raise ValueError("unexpected deviation from reference")
    different = native != split
    native_error = native != target
    split_error = split != target
    if np.any(different & native_error & split_error):
        raise ValueError("neither decoder chose the reference word")
    disputed = 0
    for index in ties:
        if different[index]:
            if native_error[index] or int(native[index]) % 2:
                raise ValueError("disputed midpoint no longer rounds to even in RITK")
            disputed += 1
    return {
        "ritk_closer": int(np.count_nonzero(different & split_error)) - disputed,
        "openjpeg_closer": int(np.count_nonzero(different & native_error)),
        "disputed_ties": disputed,
        "all_ties": len(ties),
        "agree_off_target": int(np.count_nonzero(~different & native_error)),
        "ritk_off_target": int(np.count_nonzero(native_error)),
        "openjpeg_off_target": int(np.count_nonzero(split_error)),
    }


def verify(streams, observations, native, split, expected):
    """Compare every sample and require the independent MPFR volume digest."""
    digest = hashlib.sha256()
    counts = Counter()
    largest = 0.0
    for coeff, first, second in zip(
        frames(streams, observations, expected["images"]), native, split, strict=True
    ):
        target, ties, radius = reconstruct(coeff)
        largest = max(largest, radius)
        digest.update(target)
        counts.update(compare_frame(target, ties, first, second))
    actual = {**counts, "sha256": digest.hexdigest()}
    if actual != expected["reference"]:
        raise ValueError(f"mathematical reconstruction changed: {actual}")
    return {**actual, "maximum_radius": largest, "samples": native.size}
