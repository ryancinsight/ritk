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
    solver.SetMaximumRMSError(0.0)
    solver.SetPropagationScaling(propagation)
    solver.SetCurvatureScaling(curvature)
    result = solver.Execute(image(phi), image(speed))
    field = sitk.GetArrayFromImage(result)
    assert np.isfinite(field).all()
    inside = field < 0
    print(name, "iterations", solver.GetElapsedIterations(), "rms", solver.GetRMSChange(),
          "inside", inside.sum(), "x bounds", np.where(inside)[2].min(initial=1000),
          np.where(inside)[2].max(initial=-1))
    print("radius max", radius[inside].max(initial=0.0))
    phi.astype("<f4").tofile(root / (name + ".phi"))
    speed.astype("<f4").tofile(root / (name + ".speed"))
    inside.astype("u1").tofile(root / (name + ".mask"))


if __name__ == "__main__":
    print(sitk.Version())
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    root = Path(sys.argv[1])
    for case, spacing in [("iso", (1., 1., 1.)), ("aniso", (1.5, 1., 0.875))]:
        z, y, x = np.ogrid[-12:13, -12:13, -12:13]
        radius = np.sqrt((z * spacing[0])**2 + y**2 + (x * spacing[2])**2)
        speed = 1. - .972 * np.exp(-.5 * ((radius - 7.) / .8)**2)
        run(root, "gac-" + case, radius - 4.75, speed, spacing, .85, 1.)
        thin = np.where(np.abs(radius - 7.) <= .5, .028, 1.)
        run(root, "shape-" + case, radius - 4.75, thin, spacing, .85, 1.)
