"""Independent sparse-field reference. Arrays are always indexed z,y,x."""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def run(root, name, phi, speed, spacing, propagation, curvature):
    def image(data):
        result = sitk.GetImageFromArray(data.astype(np.float32))
        result.SetSpacing(spacing[::-1])
        return result

    if name.startswith("gac"):
        solver = sitk.GeodesicActiveContourLevelSetImageFilter()
        solver.SetAdvectionScaling(1.0)
    else:
        solver = sitk.ShapeDetectionLevelSetImageFilter()
    solver.SetNumberOfIterations(2000)
    solver.SetPropagationScaling(propagation)
    solver.SetCurvatureScaling(curvature)
    seed, feature = image(phi), image(speed)
    if name == "shape-iso":
        # A 2000-iteration budget is not 2000 elapsed iterations. Compare
        # the very same speed image under both stopping rules.
        default = sitk.GetArrayFromImage(solver.Execute(seed, feature)) < 0
        elapsed = solver.GetElapsedIterations()
        residual = solver.GetRMSChange()
        assert 0 < elapsed < 2000 and residual < solver.GetMaximumRMSError()
        assert np.count_nonzero(phi < 0) < default.sum()
        assert not np.any(default & (phi > 2.75))
        print("shape-iso default RMS", solver.GetMaximumRMSError(),
              "elapsed", elapsed, "last change", residual, "inside", default.sum())
    solver.SetMaximumRMSError(0.0)
    result = solver.Execute(seed, feature)
    field = sitk.GetArrayFromImage(result)
    assert np.isfinite(field).all()
    inside = field < 0
    print(name, "iterations", solver.GetElapsedIterations(), "rms", solver.GetRMSChange(),
          "inside", inside.sum(), "x bounds", np.where(inside)[2].min(initial=1000),
          np.where(inside)[2].max(initial=-1))
    assert solver.GetElapsedIterations() == 2000
    if name == "shape-iso":
        assert np.any(inside & (phi > 2.75)) and inside.sum() > default.sum()
    phi.astype("<f4").tofile(root / (name + ".phi"))
    speed.astype("<f4").tofile(root / (name + ".speed"))
    inside.astype("u1").tofile(root / (name + ".mask"))


if __name__ == "__main__":
    print(sitk.Version())
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    root = Path(sys.argv[1])
    # Compare a flat subvoxel seed with ITK on each physical axis.
    for axis in range(3):
        spacing = [0.5, 0.5, 0.5]
        spacing[axis] = 3.
        dims = [3, 3, 3]
        dims[axis] = 15
        distance = (np.indices(dims)[axis] - 6.25) * spacing[axis]
        seed = sitk.GetImageFromArray((0.001 * distance).astype(np.float32))
        seed.SetSpacing(spacing[::-1])
        restored = sitk.GetArrayFromImage(sitk.ReinitializeLevelSet(seed, 0.0))
        np.testing.assert_allclose(restored, distance, atol=1e-5)
        restored.astype("<f4").tofile(root / f"plane{axis}.f32")

    x = np.broadcast_to(np.arange(33), (9, 9, 33))
    speed = 1. - .972 * np.exp(-.5 * (x - 16.)**2)
    run(root, "gac-plane", x - 10.25, speed, (1., 1., 1.), .6, 1.)

    for case, spacing in [("iso", (1., 1., 1.)), ("aniso", (1.5, 1., 0.875))]:
        z, y, x = np.ogrid[-12:13, -12:13, -12:13]
        radius = np.sqrt((z * spacing[0])**2 + y**2 + (x * spacing[2])**2)
        speed = 1. - .972 * np.exp(-.5 * ((radius - 7.) / .8)**2)
        run(root, "gac-" + case, radius - 4.75, speed, spacing, .85, 1.)
        thin = np.where(np.abs(radius - 7.) <= .5, .028, 1.)
        run(root, "shape-" + case, radius - 4.75, thin, spacing, .85, 1.)
