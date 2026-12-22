"""Reject persistent slowdowns in both execution orders on the same runner."""
from statistics import median


def assess(before, after):
    if len(before) != 30 or len(after) != 30 or min(*before, *after) <= 0:
        raise ValueError("expected three blocks of ten positive pairs")
    ratios = [b / a for a, b in zip(before, after, strict=True)]
    blocks = [
        (median(ratios[i:i+10:2]), median(ratios[i+1:i+10:2]))
        for i in range(0, 30, 10)
    ]
    failed = sum(min(pair) > 1.15 for pair in blocks) >= 2
    return blocks, failed
