"""Read scalar-expounded QCD independently for all 16 subbands."""

import struct

import numpy as np

if not __debug__:
    raise RuntimeError("The public fixture header checks require assertions")


def steps(s):
    assert s[:2] == bytes.fromhex("ff4f")
    i = 2
    qcd = None
    markers = []
    while s[i : i + 2] != b"\xff\x90":
        tag, n = struct.unpack_from(">HH", s, i)
        assert n >= 2 and i + 2 + n < len(s)
        d = s[i + 4 : i + 2 + n]
        markers.append(tag)
        i += 2 + n
        if tag == 0xFF51:
            assert struct.unpack(">H8IHBBB", d) == (
                0,
                512,
                512,
                0,
                0,
                512,
                512,
                0,
                0,
                1,
                143,
                1,
                1,
            )
        elif tag == 0xFF52:
            assert len(d) == 16 and d[4] == 0 and d[5] == 5 and d[9] == 0
        elif tag == 0xFF5C:
            assert len(d) == 33 and d[0] & 31 == 2
            qcd = struct.unpack(">16H", d[1:])
        else:
            assert tag == 0xFF64
    assert (
        markers == [0xFF51, 0xFF52, 0xFF5C, 0xFF64]
        and s[i + 12 : i + 14] == b"\xff\x93"
    )
    assert s[i : i + 6] == bytes.fromhex("ff90000a0000") and s[
        i + 10 : i + 12
    ] == bytes([0, 1])
    # T.800 E.1, E-3 and E-4. Midpoint indices already doubled by Tier 1.
    return np.array(
        [(2048 + (x & 2047)) * 2.0 ** (16 - (x >> 11) - 11 - 1) for x in qcd]
    )


def mask(delta):
    # OpenJPEG folds Table E.1 gains into its high-pass normalization.
    s = np.zeros((512, 512), dtype="f8")
    g = s.copy()
    s[:16, :16] = delta[0]
    g[:16, :16] = 1
    for j in range(5):
        h = 16 << j
        for offset, (x, y) in enumerate(((h, 0), (0, h), (h, h))):
            s[y : y + h, x : x + h] = delta[1 + 3 * j + offset]
            g[y : y + h, x : x + h] = 2 if offset < 2 else 4
    assert np.all(g > 0)
    return s, g


def frames(streams, observations, count):
    """Read the original codestream and the unrounded Tier 1 indices in lockstep."""
    if observations.stat().st_size != count * 512 * 512 * 8:
        raise ValueError("incomplete Tier 1 observation")
    with streams.open("rb") as source, observations.open("rb") as records:
        for frame in range(count):
            (length,) = struct.unpack("<Q", source.read(8))
            data = source.read(length)
            if len(data) != length:
                raise ValueError("truncated JPEG 2000 frame")
            delta = steps(data)
            if frame == 0:
                step, gain = mask(delta)
                first = delta
            elif not np.array_equal(first, delta):
                raise ValueError("quantization changed within the fixture")
            raw = np.fromfile(records, dtype="<i4", count=512**2).reshape(512, 512)
            observed = np.fromfile(records, dtype="<f4", count=512**2).reshape(512, 512)
            if raw.min() <= -(2**24) or raw.max() >= 2**24:
                raise ValueError("midpoint index exceeds exact binary32 range")
            # <24 integer bits times a 12-bit significand, then a power of two.
            # This product is exact in binary64, before applying orientation gain.
            coeff = raw * step
            if not np.array_equal(coeff.astype("f4"), observed):
                raise ValueError("QCD dequantization disagrees with Tier 1")
            yield coeff * gain
        if source.read(1) or records.read(1):
            raise ValueError("extra frames")
