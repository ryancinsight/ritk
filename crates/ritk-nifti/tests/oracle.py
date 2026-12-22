"""Independent single-file and paired NIfTI-1/2 oracle."""
import ast
import gzip
import itertools
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

TYPES = "u1 i1 u2 i2 u4 i4 u8 i8 f4 f8".split()
PAIRS = {1: nib.Nifti1Pair, 2: nib.Nifti2Pair}
CASE_COUNT = 2 * 2 * len(TYPES) * 2 * 2 + 24
SHAPE = (4, 3, 2)
EXT = b"ritk-independent-extension"
OPAQUE = b"\x01\x00\xfeopaque\x00\x02"
EDITED = b"edited by ritk, independent payload"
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


def member(path):
    content = path.read_bytes()
    return gzip.decompress(content) if path.suffix == ".gz" else content


def pair_map(cls, header, image):
    # NiBabel's filename inference assumes identical compression for both files.
    return cls.make_file_map({"header": str(header), "image": str(image)})


def generate(root):
    # The pinned nibabel wheel includes this public multi-volume test image.
    example = Path(nib.__file__).parent / "tests/data/example4d.nii.gz"
    (root / "example.nii.gz").write_bytes(example.read_bytes())
    for version, cls in PAIRS.items():
        series = cls.from_image(nib.load(example))
        series.header.extensions.clear()
        header_path = root / f"example{version}.hdr"
        series.to_filename(header_path)
        assert header_path.stat().st_size == cls.header_class.sizeof_hdr
    names = []
    for version, endian, kind, mode, paired in itertools.product(
            (1, 2), "<>", TYPES, ("identity", "scaled"), (False, True)):
        cls = PAIRS[version] if paired else (nib.Nifti1Image if version == 1 else nib.Nifti2Image)
        header = cls.header_class(endianness=endian)
        header.set_data_dtype(kind)
        data = samples(kind)
        if paired and kind == "u1":
            # A raw .img may begin with gzip magic.
            data[0, 0, 0], data[1, 0, 0] = 0x1F, 0x8B
        img = cls(data, None, header=header)
        img.set_qform(Q, code=1)
        img.set_sform(S, code=2 if mode == "scaled" else 0)
        img.header.set_xyzt_units("mm", "sec")
        img.header["descrip"] = b"independent oracle"
        img.header["aux_file"] = b"oracle.lut"
        img.header.set_dim_info(freq=0, phase=1, slice=2)
        img.header.set_intent("t test", (17,), name="independent")
        img.header["cal_min"], img.header["cal_max"] = -6., 7.
        img.header["slice_code"], img.header["slice_start"], img.header["slice_end"] = 2, 0, 1
        img.header["slice_duration"], img.header["toffset"] = 0.125, 1.5
        img.header.extensions.append(nib.nifti1.Nifti1Extension(6, EXT))
        img.header.extensions.append(nib.nifti1.Nifti1Extension(4242, OPAQUE))
        img.header.set_slope_inter(*((1., 0.) if mode == "identity" else (-0.5, 8.)))
        name = f"{version}-{'be' if endian == '>' else 'le'}-{kind}-{mode}"
        if paired:
            name += "-pair"
        folder = root / name
        folder.mkdir()
        names.append(name)
        if paired:
            header_ext = ".hdr.gz" if endian == ">" else ".hdr"
            image_ext = ".img.gz" if mode == "scaled" else ".img"
            files = pair_map(cls, folder / f"in{header_ext}", folder / f"in{image_ext}")
            offset = 32 if kind.startswith("i") else 0
            img.header.set_data_offset(offset)
            img.to_file_map(files)
            proxy = cls.from_file_map(files)
            assert proxy.dataobj.offset == offset
            # Alternate which member is passed to the RITK path APIs.
            (folder / "pair").write_text(image_ext if kind.startswith("u") else header_ext)
        else:
            nib.save(img, folder / "in.nii.gz")
            proxy = nib.load(folder / "in.nii.gz")
        assert proxy.header.endianness == endian
        exact(proxy.dataobj.get_unscaled(), data)
        if paired or kind != "i2" or mode != "identity":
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
    assert len(names) == CASE_COUNT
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
    marker = folder / "pair"
    paired = marker.exists()
    suffix = marker.read_text() if paired else ".nii"

    def output(name):
        return nib.load(folder / f"{name}{suffix}")

    if paired:
        cls = PAIRS[int(folder.name.split("-")[0])]
        (path,) = folder.glob("in.hdr*")
        (payload,) = folder.glob("in.img*")
        src = cls.from_file_map(pair_map(cls, path, payload))
    else:
        src = nib.load(path)
    h, p = src.header, src.dataobj
    image = output("image")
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
    original = member(path)
    if paired:
        # The in-memory document uses the equivalent single-file layout.
        # Re-emission drops image padding and canonicalizes pair vox_offset to 0.
        offset = len(original)
        canonical = bytearray(original)
        np.frombuffer(canonical, dtype=h.structarr.dtype, count=1)["vox_offset"] = 0
        samples = member(payload)[p.offset:]
        gz = ".gz" if suffix.endswith(".gz") else ""
        assert member(folder / f"copy.hdr{gz}") == canonical
        assert member(folder / f"copy.img{gz}") == samples
        header, image_path = folder / "mixed.hdr.gz", folder / "mixed.img"
        assert member(header) == canonical
        assert member(image_path) == samples
        mixed = cls.from_file_map(pair_map(cls, header, image_path))
        exact(mixed.dataobj.get_unscaled(), raw)
    else:
        offset = p.offset
        assert (folder / "copy.nii").read_bytes() == original
    assert [(e.get_code(), e.content) for e in output("copy").header.extensions] == [
        (6, EXT), (4242, OPAQUE)]
    # Header fields and extensions survive the image metadata round trip.
    meta = output("meta")
    for key in ("descrip", "aux_file", "intent_code", "intent_name", "intent_p1",
                "intent_p2", "intent_p3", "dim_info", "qform_code", "sform_code",
                "xyzt_units", "slice_code", "slice_start", "slice_end",
                "slice_duration", "toffset", "cal_min", "cal_max"):
        np.testing.assert_array_equal(meta.header[key], h[key], err_msg=key)
    assert [(e.get_code(), e.content) for e in meta.header.extensions] == [
        (e.get_code(), e.content) for e in h.extensions]
    # RITK writes an independently readable edit with an opaque block retained,
    # a deleted/replaced comment, and recomputed prefix length.
    edit = output("edited")
    assert edit.header["descrip"] == b"edited by RITK"
    assert [(e.get_code(), e.content) for e in edit.header.extensions] == [
        (4242, OPAQUE), (6, EDITED)]
    exact(edit.dataobj.get_unscaled(), expected)
    np.testing.assert_allclose(edit.affine, src.affine, atol=1e-6)
    np.testing.assert_allclose(meta.affine, src.affine, atol=1e-6)
    fields = np.frombuffer(original, dtype=h.structarr.dtype, count=1)[0]
    parsed = (folder / "header").read_text().translate(str.maketrans("", "", "[],"))
    np.testing.assert_array_equal(np.fromstring(parsed, sep=" "), [
        *h["dim"], *h["pixdim"], h["datatype"], h["bitpix"], offset,
        h["qform_code"], h["sform_code"], h["xyzt_units"],
        fields["scl_slope"], fields["scl_inter"]])
    stored = output("stored")
    assert type(stored) is type(src)
    exact(stored.dataobj.get_unscaled(), raw)
    assert (stored.dataobj.slope, stored.dataobj.inter) == (p.slope, p.inter)
    np.testing.assert_allclose(stored.affine, src.affine, atol=1e-6)
    if h["datatype"] == 768:
        labels = output("labels")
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
        for version, suffix in [(1, ".hdr"), (2, ".img.gz")]:
            source = nib.load(root / f"example{version}.hdr")
            result = nib.load(root / f"series{version}{suffix}")
            assert type(result) is type(source) is PAIRS[version]
            np.testing.assert_array_equal(result.get_fdata(), source.get_fdata().astype("f4"))
            np.testing.assert_allclose(result.affine, source.affine, atol=1e-5)
            print(f"NIfTI-{version} pair: {np.prod(source.shape)} samples passed")
        cases = (root / "cases").read_text().splitlines()
        assert len(cases) == CASE_COUNT
        for case in cases:
            try:
                verify(root / case)
            except Exception as error:
                raise AssertionError(case) from error
        print(f"{len(cases)} cases passed with nibabel {nib.__version__}")
