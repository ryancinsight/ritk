"""Independent nibabel layout audit for shared RITK wire constants."""
from pathlib import Path
import sys
import re
import struct

import nibabel as nib
import numpy as np

path = Path(sys.argv[1])
consts = {
    k: int(v)
    for k, v in re.findall(r"pub const (\w+): usize = (\d+);", path.read_text())
}
consts["NIFTI_MAGIC"] = consts["LEN"] - 4
fields = {
    "sizeof_hdr": "SIZEOF_HDR",
    "extents": "EXTENTS",
    "regular": "REGULAR",
    "dim": "DIM",
    "datatype": "DATATYPE",
    "bitpix": "BITPIX",
    "pixdim": "PIXDIM",
    "vox_offset": "VOX_OFFSET",
    "descrip": "DESCRIP",
}
for cls in (nib.AnalyzeHeader, nib.Nifti1Header):
    dtype = cls.template_dtype
    assert dtype.itemsize == consts["LEN"] == 348
    specific = (
        {"funused1": "SCALE"} if cls is nib.AnalyzeHeader
        else {"scl_slope": "SCALE", "magic": "NIFTI_MAGIC"}
    )
    for field, constant in (fields | specific).items():
        assert dtype.fields[field][1] == consts[constant], (cls, field)
    assert dtype.fields["dim"][0].subdtype == (np.dtype("<i2"), (8,))
    assert dtype.fields["pixdim"][0].subdtype == (np.dtype("<f4"), (8,))
    assert dtype.fields["descrip"][0].itemsize == consts["DESCRIP_LEN"]
    print(f"{cls.__name__}: all shared offsets, shapes, widths verified")
dtype = nib.Spm99AnalyzeHeader.template_dtype
assert dtype.fields["origin"][1] == 253
record = np.zeros((), dtype=dtype.newbyteorder("<"))
record["sizeof_hdr"] = 348
record["extents"] = 16384
record["regular"] = b"r"
record["dim"][:5] = [4, 4, 3, 2, 1]
record["datatype"] = 4
record["bitpix"] = 16
record["pixdim"][:5] = [4, 3.75, 2.5, 1.25, 1]
record["scl_slope"] = 2.5
record["descrip"] = b"wire fixture"
record["origin"][:3] = [-1, 3, -2]
expected = bytearray(348)
for fmt, offset, value in [
    ("i", 0, 348), ("i", 32, 16384), ("h", 40, 4), ("h", 42, 4),
    ("h", 44, 3), ("h", 46, 2), ("h", 48, 1), ("h", 70, 4),
    ("h", 72, 16), ("f", 76, 4.0), ("f", 80, 3.75), ("f", 84, 2.5),
    ("f", 88, 1.25), ("f", 92, 1.0), ("f", 112, 2.5),
    ("h", 253, -1), ("h", 255, 3), ("h", 257, -2),
]:
    struct.pack_into("<" + fmt, expected, offset, value)
expected[38] = ord("r")
expected[148:160] = b"wire fixture"
assert bytes(expected) == record.tobytes()
print(f"SPM99AnalyzeHeader: exact 348-byte golden test fixture verified (nibabel {nib.__version__})")

# The zero sentinel cannot represent just index zero on a larger grid.
for cls in (nib.Nifti1Header, nib.Nifti2Header):
    hdr = cls()
    hdr.set_data_shape((2, 3, 4))
    hdr.set_dim_info(slice=2)
    hdr["slice_code"] = 3
    hdr["slice_duration"] = 0.0625
    hdr["slice_start"] = 1
    hdr["slice_end"] = 1
    assert hdr.get_slice_times() == (None, 0.0, None, None)
    hdr.set_data_shape((2, 3, 3))
    hdr["slice_start"] = 0
    hdr["slice_end"] = 0
    assert all(t is not None for t in hdr.get_slice_times())
    hdr.set_data_shape((2, 3, 1))
    assert hdr.get_slice_times() == (0.0,)
    print(f"{cls.__name__}: slice_end zero sentinel verified")
