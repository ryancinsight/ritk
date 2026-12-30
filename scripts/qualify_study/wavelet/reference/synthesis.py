"""Certified direct inverse 9/7 synthesis for the pinned 512-square studies."""

import math
from fractions import Fraction
from functools import cache
from itertools import islice

import numpy as np

from .field import enclose, exact, intervals, resolve, weights


@cache
def kernel(n):
    """Derive filter rows and bound their complete and low-band absolute sums."""
    # Each interval must identify one binary64 weight. Finer brackets
    # affect construction cost only, never the value that we accept.
    bracket = next(islice(intervals(), 199, None))
    indices = np.zeros((9, n), dtype=np.intp)
    factors = np.zeros((9, n, 1))
    whole = low = Fraction(0)
    denominator = 0
    for i in range(n):
        j = 0
        total = Fraction(0)
        for band, row in enumerate(weights(n, i)):
            for index, weight in sorted(row.items()):
                if weight == 0:
                    continue
                a, b = enclose(weight, bracket)
                v = float(a)
                if v != float(b) or not v or not 0 <= index < n // 2:
                    raise ArithmeticError("uncertified synthesis tap")
                denominator = max(denominator, v.as_integer_ratio()[1].bit_length() - 1)
                total += max(abs(a), abs(b))
                indices[j, i] = index + band * (n // 2)
                factors[j, i, 0] = v
                j += 1
            if not band:
                low = max(low, total)
        whole = max(whole, total)
    # QCD doubles the midpoint index, so the worst input denominator
    # exponent is 31+11+1-16. Across ten passes even the smallest nonzero
    # partial sum is normal. The absolute row sum also bounds overflow.
    if 27 + 10 * denominator > 1022 or whole >= 4:
        raise ArithmeticError("synthesis exceeds the proven exponent bounds")
    return indices, factors, whole, low


def apply(src, indices, factors):
    """Each row has <=9 taps. Evaluate the same ordered sum in each column."""
    out = np.zeros_like(src, order="C")
    for index, factor in zip(indices, factors, strict=True):
        out += src[index] * factor
    return out


def reconstruct(coeff):
    """Return signed samples, exact midpoint locations and the forward error bound."""
    if (
        coeff.dtype != np.float64
        or coeff.shape != (512, 512)
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("expected one finite binary64 coefficient plane")
    scaled = np.ldexp(coeff, 27)
    if np.max(np.abs(coeff)) >= 2**41 or not np.array_equal(scaled, np.trunc(scaled)):
        raise ValueError("coefficient outside the QCD dyadic domain")
    plane = coeff.copy()
    error = Fraction(0)
    # A term encounters one rounded coefficient, one product and <=9 sums.
    gamma = (1 + Fraction(1, 2**53)) ** 11 - 1
    for n in (32, 64, 128, 256, 512):
        indices, factors, whole, low = kernel(n)
        block = plane[:n, :n]
        rows = Fraction(float(np.max(np.abs(block))))
        # Horizontal synthesis then vertical synthesis with mirrored boundaries.
        horizontal = apply(block.T, indices, factors).T
        cols = Fraction(float(np.max(np.abs(horizontal))))
        block[:] = apply(horizontal, indices, factors)
        # Previous error lives only in LL. Fresh row error reaches every
        # vertical band, so the complete norm acts on it one more time.
        error = low**2 * error + gamma * whole * (whole * rows + cols)
    radius = math.nextafter(float(error), math.inf) if error else 0.0
    lo = np.rint(np.nextafter(plane - radius, -np.inf))
    hi = np.rint(np.nextafter(plane + radius, np.inf))
    result = np.rint(plane)
    ties = set()
    for y, x in np.argwhere(lo != hi).tolist():
        value, tie = resolve(exact(coeff, y, x))
        if not lo[y, x] <= value <= hi[y, x]:
            raise ArithmeticError("exact value escaped the reconstruction bound")
        result[y, x] = value
        if tie:
            ties.add((y, x))
    if not np.isfinite(result).all() or result.min() < -32768 or result.max() > 32767:
        raise ArithmeticError("reference result exceeds signed storage")
    return result.astype("<i2"), ties, radius
