"""Independent single-file oracle. Paired ni1/ni2 support tracks #1635."""
import ast
import gzip
import itertools
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

TYPES = "u1 i1 u2 i2 u4 i4 u8 i8 f4 f8".split()
SHAPE = (4, 3, 2)
EXT = b"ritk-independent-extension"
Q = np.diag([1.25, 2.5, -4., 1.])
Q[:3, 3] = [7, -11, 13]
S = np.array([[0, -2.5, 0, -9], [1.25, 0, 0, 21],
              [0, 0, -4, 6], [0, 0, 0, 1.]])


def samples(kind):
    data = np.arange(np.prod(SHAPE), dtype=kind)
    if kind.startswith("f"):
        data[:4] = [-0., -2.125, np.nextafter(1., 2.), 1.75]
    else:
        bounds = np.iinfo(kind)
        data[:2] = [bounds.min, bounds.max]
        if kind[1] in "48":
            data[2] = 2**24 + 1
        if kind[1] == "8":
            data[3:5] = [2**53 + 1, 2**62 + 2**38 + 1]
    return data.reshape(SHAPE, order="F")


def generate(root):
    # The pinned nibabel wheel includes this public multi-volume test image.
    example = Path(nib.__file__).parent / "tests/data/example4d.nii.gz"
    (root / "example.nii.gz").write_bytes(example.read_bytes())
    names = []
    for version, endian, kind, mode in itertools.product(
            (1, 2), "<>", TYPES, ("identity", "scaled")):
        cls = nib.Nifti1Image if version == 1 else nib.Nifti2Image
        header = cls.header_class(endianness=endian)
        header.set_data_dtype(kind)
        data = samples(kind)
        img = cls(data, None, header=header)
        img.set_qform(Q, code=1)
        img.set_sform(S, code=2 if mode == "scaled" else 0)
        img.header.set_xyzt_units("mm", "sec")
        img.header["descrip"] = b"independent oracle"
        img.header.extensions.append(nib.nifti1.Nifti1Extension(6, EXT))
        img.header.set_slope_inter(*((1., 0.) if mode == "identity" else (-0.5, 8.)))
        name = f"{version}-{'be' if endian == '>' else 'le'}-{kind}-{mode}"
        folder = root / name
        folder.mkdir()
        names.append(name)
        nib.save(img, folder / "in.nii.gz")
        proxy = nib.load(folder / "in.nii.gz")
        assert proxy.header.endianness == endian
        exact(proxy.dataobj.get_unscaled(), data)
        if kind != "i2" or mode != "identity":
            continue
        original = gzip.decompress((folder / "in.nii.gz").read_bytes())
        for case, slope, inter in [
                ("zero", 0, np.nan), ("nan", np.nan, 7), ("pos", np.inf, 7),
                ("neg", -np.inf, 7), ("invalid", 2, np.nan), ("repair", 1, 0)]:
            variant = root / f"{name}-{case}"
            names.append(variant.name)
            variant.mkdir()
            raw = bytearray(original)
            fields = np.frombuffer(raw, dtype=proxy.header.structarr.dtype, count=1)
            fields["scl_slope"], fields["scl_inter"] = slope, inter
            if case == "repair":
                fields["pixdim"][0, :4] = [-2, -3, 0, 4]
            if case in ("repair", "invalid"):
                (variant / case).touch()
            (variant / "in.nii.gz").write_bytes(gzip.compress(raw))
    assert len(names) == 104
    (root / "cases").write_text("\n".join(names))


def exact(a, b):
    assert a.shape == b.shape and a.dtype.newbyteorder("=") == b.dtype.newbyteorder("=")
    assert a.astype(a.dtype.newbyteorder("=")).tobytes() == b.astype(b.dtype.newbyteorder("=")).tobytes()


def verify(folder):
    path = folder / "in.nii.gz"
    if (folder / "invalid").exists():
        try:
            nib.load(path)
        except nib.spatialimages.HeaderDataError:
            return
        raise AssertionError("accepted nonfinite active intercept")
    src = nib.load(path)
    h, p = src.header, src.dataobj
    image = nib.load(folder / "image.nii")
    assert type(image) is type(src) and image.shape == SHAPE
    raw = p.get_unscaled()
    expected = raw if (p.slope, p.inter) == (1, 0) else src.get_fdata()
    expected = expected.astype("f4")
    assert (image.dataobj.slope, image.dataobj.inter) == (1, 0)
    exact(image.dataobj.get_unscaled(), expected)
    exact(np.fromfile(folder / "pixels", dtype="<f4"), expected.ravel(order="F"))
    grid = np.array(ast.literal_eval((folder / "grid").read_text())).reshape(3, 4)
    ras = src.affine.copy()
    if (folder / "repair").exists():
        ras[:3, :3] = np.diag([1, 1, -4])
    np.testing.assert_allclose(grid, np.diag([-1, -1, 1]) @ ras[:3, ::-1], atol=1e-6)
    if (folder / "repair").exists():
        # nifti_clib uses sign and unit fallback. nibabel uses +1 and abs.
        for obj, diag in [(src, [3, 1, 4]), (image, [1, 1, -4])]:
            affine = Q.copy()
            affine[:3, :3] = np.diag(diag)
            np.testing.assert_allclose(obj.affine, affine, atol=1e-6)
        return
    np.testing.assert_allclose(image.affine, src.affine, atol=1e-6)
    original = gzip.decompress(path.read_bytes())
    assert (folder / "copy.nii").read_bytes() == original
    assert nib.load(folder / "copy.nii").header.extensions[0].get_content() == EXT
    fields = np.frombuffer(original, dtype=h.structarr.dtype, count=1)[0]
    parsed = (folder / "header").read_text().translate(str.maketrans("", "", "[],"))
    np.testing.assert_array_equal(np.fromstring(parsed, sep=" "), [
        *h["dim"], *h["pixdim"], h["datatype"], h["bitpix"], p.offset,
        h["qform_code"], h["sform_code"], h["xyzt_units"],
        fields["scl_slope"], fields["scl_inter"]])
    stored = nib.load(folder / "stored.nii")
    assert type(stored) is type(src)
    exact(stored.dataobj.get_unscaled(), raw)
    assert (stored.dataobj.slope, stored.dataobj.inter) == (p.slope, p.inter)
    np.testing.assert_allclose(stored.affine, src.affine, atol=1e-6)
    if h["datatype"] == 768:
        labels = nib.load(folder / "labels.nii")
        assert type(labels) is type(src)
        np.testing.assert_allclose(labels.affine, src.affine, atol=1e-6)
        exact(labels.dataobj.get_unscaled(), raw)
        np.testing.assert_array_equal(np.asarray(labels.dataobj), raw)


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "generate":
        generate(root)
    else:
        src = nib.load(root / "example.nii.gz")
        result = nib.load(root / "series.nii")
        assert len(src.shape) == 4 and src.shape[-1] > 1
        np.testing.assert_array_equal(result.get_fdata(), src.get_fdata().astype("f4"))
        np.testing.assert_allclose(result.affine, src.affine, atol=1e-5)
        print(f"example4d: {src.shape}, {np.prod(src.shape)} samples passed")
        cases = (root / "cases").read_text().splitlines()
        assert len(cases) == 104
        for case in cases:
            try:
                verify(root / case)
            except Exception as error:
                raise AssertionError(case) from error
        print(f"{len(cases)} cases passed with nibabel {nib.__version__}")
