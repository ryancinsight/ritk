"""Inspect only synthetic files emitted by the storage probe."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

print("h5py", h5py.__version__, "HDF5", h5py.version.hdf5_version)
for size in (16, 64, 96):
    path = Path(sys.argv[1]) / f"synthetic-{size}.h5"
    with h5py.File(path, "r") as f:
        m = json.loads(f["meta"][:].tobytes())
        assert m["format"] == "ritk-subject-draft-2"
        assert m["timepoints"] == [["a", "baseline"], ["b", "follow-up"]]
        assert m["points"] == [["tip", "a", "user", 1]]
        assert m["agents"] == [["user", "reader"]]
        assert m["history"] == [
            {"agent": "user", "target": {"Mapping": "field"}, "action": "review"}
        ]
        np.testing.assert_array_equal(f["points/tip"][:], [[3.125, 4.5, 2.375]])
        (edge,) = m["transforms"]
        assert (edge["from"], edge["to"]) == ("a", "b")
        assert edge["steps"][0]["Cubic"]["dims"] == [size] * 3
        for i in range(3):
            ds = f[f"transforms/field/0/{i}"]
            assert ds.dtype == np.dtype("<f8") and ds.shape == (size,) * 3
            assert np.all(ds[:] == i + 0.125)
        for key in ("a", "b"):
            assert np.all(f["images/" + key][:] == 1.0)
        print(size, "OK")
