"""Round-trip native ITK files through the Rust adapter and re-open in SimpleITK."""

import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import scipy.io as mat
import SimpleITK as itk


def fixtures(d):
    center = [2.0, 1.5, -1.0][:d]
    tr = itk.TranslationTransform(d, [0.125, -0.25, 0.0625][:d])
    aff = itk.AffineTransform(d)
    aff.SetCenter(center)
    m = np.eye(d)
    m[0, 1] = 0.125
    m[-1, 0] = -0.0625
    aff.SetMatrix(m.ravel())
    aff.SetTranslation([0.1, 0.075, 0.05][:d])
    scale = itk.ScaleTransform(d, [1.125, 0.875, 0.9375][:d])
    scale.SetCenter(center)
    yield "identity", itk.Transform(d, itk.sitkIdentity)
    yield "translation", tr
    yield "affine", aff
    yield "scale", scale
    if d == 2:
        yield "euler", itk.Euler2DTransform(center, 0.25, [0.4, -0.1])
    else:
        e = itk.Euler3DTransform(center, 0.2, -0.3, 0.15, [0.4, -0.1, 0.05])
        yield "zxy", e
        e.SetComputeZYX(True)
        yield "zyx", e
        yield (
            "versor",
            itk.VersorRigid3DTransform([0.2, 0.3, 0.4], 0.35, [0.2, 0.3, 0.4], center),
        )
    # A rotated physical lattice. The random cloud lies inside both fields.
    shape = [8, 7, 6][:d]
    origin = [7.0, -4.0, -5.0][:d]
    spacing = [1.25, 1.5, 2.0][:d]
    orient = np.eye(d)
    orient[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    coeff = np.random.default_rng(1606 + d).uniform(-0.125, 0.125, (*shape[::-1], d))
    image = itk.GetImageFromArray(coeff, isVector=True)
    image.SetOrigin(origin)
    image.SetDirection(orient.ravel())
    image.SetSpacing(spacing)
    field = itk.DisplacementFieldTransform(image)
    spline = itk.BSplineTransform(d, 3)
    spline.SetFixedParameters([*shape, *origin, *spacing, *orient.ravel()])
    spline.SetParameters(np.moveaxis(coeff, -1, 0).copy().ravel())
    yield "dense", field
    yield "cubic", spline
    yield "chain", itk.CompositeTransform([spline, field, aff, tr])
    yield "long", itk.CompositeTransform([tr] * 9 + [aff, tr])


def entries(t):
    if t.GetName() == "CompositeTransform":
        return [t.GetNthTransform(i) for i in range(t.GetNumberOfTransforms())]
    return [t]


def arrays(t, ref):
    assert t.GetName() == ref.GetName(), (t.GetName(), ref.GetName())
    for a, b in zip(entries(t), entries(ref), strict=True):
        assert a.GetName() == b.GetName()
        np.testing.assert_array_equal(a.GetFixedParameters(), b.GetFixedParameters())
        np.testing.assert_array_equal(a.GetParameters(), b.GetParameters())


def verify(exe, root, d, name, t):
    rng = np.random.default_rng(1852)
    pts = rng.uniform([1.0, -0.5, -1.5][:d], [3.0, 1.0, 0.5][:d], (256, d))
    # Additional probes outside the lattice and straddling ITK's half-voxel faces.
    if name in ("dense", "cubic", "chain"):
        extra = [
            [1.0, -4.0 + 1.25 * i, 0.0][:d]
            for i in (-1.0, -0.501, -0.5, -0.499, 7.499, 7.5, 7.501, 9.0)
        ]
        pts = np.vstack([pts, extra])
    x = "".join(" ".join(map(str, p)) + "\n" for p in pts)
    expected = np.array([t.TransformPoint(p) for p in pts])
    exts = ["tfm", "h5"] + ([] if t.GetName() == "CompositeTransform" else ["mat"])
    for fmt in exts:
        src = root / f"{d}-{name}.{fmt}"
        itk.WriteTransform(t, str(src))
        arrays(itk.ReadTransform(str(src)), t)
        prefix = str(src) + "-rust"
        output = subprocess.check_output([exe, str(src), prefix], text=True, input=x)
        actual = np.fromstring(output, sep=" ").reshape(-1, d)
        assert actual.shape == expected.shape
        worst = np.max(np.linalg.norm(actual - expected, axis=1))
        assert worst < 1e-11, (name, fmt, worst)
        for ext in exts + ["live.h5"]:
            dest = prefix + "." + ext
            read = itk.ReadTransform(dest)
            if ext != "live.h5":
                arrays(read, t)
            error = np.max(
                np.linalg.norm(
                    [
                        np.array(read.TransformPoint(p)) - q
                        for p, q in zip(pts, expected, strict=True)
                    ],
                    axis=1,
                )
            )
            assert error < 1e-11, (name, fmt, ext, error)
            worst = max(worst, error)
        with h5py.File(prefix + ".h5") as f:
            assert (
                h5py.check_string_dtype(
                    f["TransformGroup/0/TransformType"].dtype
                ).length
                is None
            )
            assert len(f["TransformGroup"]) == len(entries(t)) + int(
                t.GetName() == "CompositeTransform"
            )
        if fmt == "mat":
            ref = mat.loadmat(src)
            raw = mat.loadmat(prefix + ".mat")
            assert list(ref) == list(raw)
            for k in ref:
                np.testing.assert_array_equal(raw[k], ref[k])
        print(d, name, fmt, len(pts), len(exts) + 1, worst, flush=True)


def invalid(exe, root):
    for case in ["gap", "rank", "ambiguous", "missing", "nonfinite", "integer"]:
        src = root / (case + ".h5")
        itk.WriteTransform(itk.TranslationTransform(2, [0.5, 0.25]), str(src))
        with h5py.File(src, "r+") as f:
            node = f["TransformGroup/0"]
            key = "TransformParameters"
            if case == "gap":
                f.move("TransformGroup/0", "TransformGroup/1")
            elif case == "rank":
                del node[key]
                node[key] = np.ones((2, 1))
            elif case == "ambiguous":
                node["TransformParamaters"] = node[key]
            elif case == "missing":
                del node["TransformFixedParameters"]
            elif case == "nonfinite":
                node[key][0] = np.inf
            elif case == "integer":
                del node[key]
                node[key] = np.array([1, 2], dtype=np.int32)
        prefix = str(src) + "-rust"
        result = subprocess.run(
            [exe, str(src), prefix],
            check=False,
            input="",
            text=True,
            capture_output=True,
        )
        assert result.returncode == 1 and "panicked" not in result.stderr, (
            case,
            result,
        )
        assert not list(root.glob(src.name + "-rust*"))
        print("refused", case, result.stderr.splitlines()[0], flush=True)


if __name__ == "__main__":
    print(itk.Version_VersionString(), h5py.__version__, np.__version__, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        for dim in (2, 3):
            for key, transform in fixtures(dim):
                verify(sys.argv[1], Path(folder), dim, key, transform)
        invalid(sys.argv[1], Path(folder))
