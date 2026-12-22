"""Write the chunked MINC2 reader fixtures with the system libhdf5 (ctypes).

Usage: python3 -I generate.py OUTPUT_DIR

libminc creates a compressed image with H5Pset_layout(H5D_CHUNKED),
H5Pset_chunk and H5Pset_deflate (libsrc2/volume.c, micreate_volume_image).
This script calls the same libhdf5 entry points, so the fixtures carry
libhdf5's own superblock, v1 object headers, symbol-table groups and v1
B-tree chunk index. The voxels and attributes match
`scaled_fixture::write_scaled_integer_fixture` for the same shape: stored
value index * 7 % 101, valid_range [0, 100], per-slice image-min and
image-max (the first shape[0] entries of MINIMA and MAXIMA), unit steps and
zero starts. Chunks are ceil(extent / 2) on every axis of the image and of
the per-slice range datasets, so the even ALIGNED shape tiles exactly and
the odd EDGE shape has a partial edge chunk on every axis.
"""

import ctypes
import pathlib
import sys

ALIGNED = (4, 6, 40)
EDGE = (3, 9, 41)
MINIMA = (-1000.0, 0.0, 10.0, -5.0)
MAXIMA = (1000.0, 200.0, 20.0, 5.0)
DIMORDER = b"zspace,yspace,xspace"
DIRECTIONS = {"zspace": (0.0, 0.0, 1.0), "yspace": (0.0, 1.0, 0.0), "xspace": (1.0, 0.0, 0.0)}

lib = ctypes.CDLL("libhdf5_serial.so.103")
hid = ctypes.c_int64
hsize = ctypes.c_uint64
for name, restype in [
    ("H5Fcreate", hid), ("H5Gcreate2", hid), ("H5Screate", hid),
    ("H5Screate_simple", hid), ("H5Pcreate", hid), ("H5Dcreate2", hid),
    ("H5Acreate2", hid), ("H5Tcopy", hid),
]:
    getattr(lib, name).restype = restype
lib.H5open()


def global_id(symbol):
    return hid.in_dll(lib, symbol).value


I16 = global_id("H5T_STD_I16LE_g")
I32 = global_id("H5T_STD_I32LE_g")
F64 = global_id("H5T_IEEE_F64LE_g")
DCPL_CLASS = global_id("H5P_CLS_DATASET_CREATE_ID_g")
FAPL_CLASS = global_id("H5P_CLS_FILE_ACCESS_ID_g")
H5P_DEFAULT = hid(0)
H5S_ALL = hid(0)


def check(status, what):
    if status < 0:
        raise RuntimeError(f"libhdf5 call failed: {what}")
    return status


def space(dims):
    if not dims:
        return hid(check(lib.H5Screate(0), "H5Screate scalar"))
    array = (hsize * len(dims))(*dims)
    return hid(check(lib.H5Screate_simple(len(dims), array, None), "H5Screate_simple"))


def attribute(obj, name, dtype, dims, payload):
    attr = check(lib.H5Acreate2(obj, name.encode(), hid(dtype), space(dims), H5P_DEFAULT, H5P_DEFAULT), name)
    check(lib.H5Awrite(hid(attr), hid(dtype), payload), name)
    lib.H5Aclose(hid(attr))


def doubles(values):
    return (ctypes.c_double * len(values))(*values)


def dataset(parent, name, dtype, dims, payload, deflate):
    dcpl = hid(check(lib.H5Pcreate(hid(DCPL_CLASS)), "H5Pcreate"))
    chunk = tuple((extent + 1) // 2 for extent in dims)
    check(lib.H5Pset_chunk(dcpl, len(chunk), (hsize * len(chunk))(*chunk)), "H5Pset_chunk")
    if deflate is not None:
        check(lib.H5Pset_deflate(dcpl, ctypes.c_uint(deflate)), "H5Pset_deflate")
    handle = check(lib.H5Dcreate2(parent, name.encode(), hid(dtype), space(dims), H5P_DEFAULT, dcpl, H5P_DEFAULT), name)
    check(lib.H5Dwrite(hid(handle), hid(dtype), H5S_ALL, H5S_ALL, H5P_DEFAULT, payload), name)
    return hid(handle)


def write(path, shape, deflate):
    fapl = hid(check(lib.H5Pcreate(hid(FAPL_CLASS)), "H5Pcreate"))
    # H5F_CLOSE_STRONG: H5Fclose also closes every object left open.
    check(lib.H5Pset_fclose_degree(fapl, 3), "H5Pset_fclose_degree")
    # H5F_ACC_TRUNC
    file = hid(check(lib.H5Fcreate(str(path).encode(), 2, H5P_DEFAULT, fapl), "H5Fcreate"))

    def group(parent, name):
        return hid(check(lib.H5Gcreate2(parent, name.encode(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), name))

    root = group(file, "minc-2.0")
    dimensions = group(root, "dimensions")
    for axis, name in enumerate(("zspace", "yspace", "xspace")):
        dim = group(dimensions, name)
        attribute(dim, "start", F64, (), doubles([0.0]))
        attribute(dim, "step", F64, (), doubles([1.0]))
        attribute(dim, "length", I32, (), (ctypes.c_int32 * 1)(shape[axis]))
        attribute(dim, "direction_cosines", F64, (3,), doubles(DIRECTIONS[name]))
    zero = group(group(root, "image"), "0")
    count = shape[0] * shape[1] * shape[2]
    voxels = (ctypes.c_int16 * count)(*[index * 7 % 101 for index in range(count)])
    image = dataset(zero, "image", I16, shape, voxels, deflate)
    text = hid(lib.H5Tcopy(hid(global_id("H5T_C_S1_g"))))
    check(lib.H5Tset_size(text, ctypes.c_size_t(len(DIMORDER))), "H5Tset_size")
    check(lib.H5Tset_strpad(text, 1), "H5Tset_strpad")  # H5T_STR_NULLPAD
    attribute(image, "dimorder", text.value, (), ctypes.c_char_p(DIMORDER))
    attribute(image, "valid_range", I16, (2,), (ctypes.c_int16 * 2)(0, 100))
    dataset(zero, "image-min", F64, (shape[0],), doubles(MINIMA[: shape[0]]), deflate)
    dataset(zero, "image-max", F64, (shape[0],), doubles(MAXIMA[: shape[0]]), deflate)
    check(lib.H5Fclose(file), "H5Fclose")


output = pathlib.Path(sys.argv[1])
write(output / "chunked.mnc", ALIGNED, None)
write(output / "chunked-deflate.mnc", ALIGNED, 4)
write(output / "chunked-deflate-edge.mnc", EDGE, 4)
