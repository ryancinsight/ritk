"""Inspect only synthetic files emitted by the storage probe."""
import json
from pathlib import Path
import sys
import h5py
import numpy as np

print("h5py", h5py.__version__, "HDF5", h5py.version.hdf5_version)
for size in (16, 64, 96):
    path = Path(sys.argv[1]) / f"synthetic-{size}.h5"
    with h5py.File(path, "r") as f:
        m = json.loads(f["meta"][:].tobytes())
        assert m["format"] == "ritk-subject-draft-1"
        edge, = m["transforms"]
        assert (edge["from"], edge["to"]) == ("a", "b")
        assert edge["steps"][0]["Cubic"]["dims"] == [size]*3
        for i in range(3):
            ds = f[f'transforms/field/0/{i}']
            assert ds.dtype == np.dtype("<f8") and ds.shape == (size,)*3
            assert np.all(ds[:] == i + .125)
        for key in ("a", "b"):
            assert np.all(f["images/"+key][:] == 1.)
        print(size, "OK")
