"""Verify physical seal and every sample independently of the Rust codec."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

for depth in (4, 64):
    path = Path(sys.argv[1]) / f"committed-{depth}.h5"
    with h5py.File(path, "r") as h:
        seal = h["commit_sha256"]
        offset = seal.id.get_offset()
        expected = bytes(seal[:])
        assert len(expected) == 32
        assert json.loads(bytes(h["meta"][:]))["agents"] == [["observer", "synthetic"]]
        a = h["images/a"]
        assert a.shape == (depth, 512, 512)
        plane = (np.arange(512 * 512) % 8192).astype("<f4").reshape(512, 512)
        for row in a:
            np.testing.assert_array_equal(row, plane)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while f.tell() < offset:
            block = f.read(min(65536, offset - f.tell()))
            assert block
            digest.update(block)
        assert f.read(32) == expected
        digest.update(bytes(32))
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    assert digest.digest() == expected
    print(f"verified {depth} MiB, sha256={digest.hexdigest()}")
