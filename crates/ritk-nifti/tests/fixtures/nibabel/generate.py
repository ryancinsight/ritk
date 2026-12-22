"""Reproduce small, synthetic NIfTI files with pinned independent NiBabel."""
import argparse
from itertools import product
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
EXTENSIONS = [(6, b"nibabel fixture"), (4242, b"\x01\x00\xfeopaque\x00\x02")]
SHAPE = (4, 3, 2)
AFFINE = np.array([[1.25, 0, 0, 7], [0, 2.5, 0, -11],
                   [0, 0, -4, 13], [0, 0, 0, 1]])


def generate(root):
    assert (nib.__version__, np.__version__) == ("5.3.2", "2.2.6")
    result = []
    for version, endian, paired in product((1, 2), ("<", ">"), (False, True)):
        image_class = {
            (1, False): nib.Nifti1Image, (2, False): nib.Nifti2Image,
            (1, True): nib.Nifti1Pair, (2, True): nib.Nifti2Pair,
        }[version, paired]
        h = image_class.header_class(endianness=endian)
        h.set_data_dtype("int16")
        values = np.arange(-12, 12, dtype="i2").reshape(SHAPE, order="F")
        image = image_class(values, None, header=h)
        image.set_qform(AFFINE, code=1)
        image.set_sform(AFFINE, code=2)
        h = image.header
        h.set_xyzt_units("mm", "sec")
        h.set_dim_info(freq=0, phase=1, slice=2)
        h.set_intent("t test", (17,), name="independent")
        h["descrip"] = b"nibabel fixture"
        h["aux_file"] = b"fixture.lut"
        h["cal_min"], h["cal_max"] = -6., 7.
        h["slice_code"], h["slice_start"], h["slice_end"] = 2, 0, 1
        h["slice_duration"], h["toffset"] = 0.125, 1.5
        h["pixdim"][4] = 2.5
        h.set_slope_inter(-0.5, 8.)
        for code, payload in EXTENSIONS:
            h.extensions.append(nib.nifti1.Nifti1Extension(code, payload))
        name = f"nifti{version}-{'le' if endian == '<' else 'be'}"
        name += "-pair.hdr" if paired else ".nii"
        path = root / name
        nib.save(image, path)
        read = nib.load(path)
        assert read.header.endianness == endian
        np.testing.assert_array_equal(read.dataobj.get_unscaled(), values)
        assert (read.dataobj.slope, read.dataobj.inter) == (-0.5, 8.)
        assert [(e.get_code(), e.content) for e in read.header.extensions] == EXTENSIONS
        result.append(path)
        if paired:
            result.append(path.with_suffix(".img"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as temp:
            paths = generate(Path(temp))
            for path in paths:
                assert path.read_bytes() == (ROOT / path.name).read_bytes(), path.name
        print(f"{len(paths)} fixture members reproduced byte for byte")
    else:
        generate(ROOT)
