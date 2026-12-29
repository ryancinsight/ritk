"""Min/max curvature flow in 3-D against an independent NumPy implementation.

Released ITK divides the time step by the squared stencil radius, and in 3-D takes
the threshold samples at angles that are not perpendicular to the gradient (#1246).
``flow`` has both forms. Its ITK form must match SimpleITK, which checks everything
the two forms share, and ritk must match the corrected form.
"""

import numpy as np
import pytest

import ritk

sitk = pytest.importorskip("SimpleITK")


def flow(image, time_step, iterations, radius, *, itk_release):
    values = image.astype(np.float64)
    index = np.indices(values.shape)

    def at(oz, oy, ox):
        clipped = (
            np.clip(index[axis] + offset, 0, values.shape[axis] - 1)
            for axis, offset in enumerate((oz, oy, ox))
        )
        return values[tuple(clipped)]

    reach = range(-radius, radius + 1)
    ball = [
        (z, y, x)
        for z in reach
        for y in reach
        for x in reach
        if z * z + y * y + x * x <= radius * radius
    ]
    step = time_step / radius**2 if itk_release else time_step
    unit = np.eye(3, dtype=int)
    for _ in range(iterations):
        gz, gy, gx = (0.5 * (at(*e) - at(*-e)) for e in unit)
        zz, yy, xx = (at(*e) - 2 * values + at(*-e) for e in unit)

        def cross(a, b):
            plus, minus = unit[a] + unit[b], unit[a] - unit[b]
            return 0.25 * (at(*plus) - at(*minus) - at(*-minus) + at(*-plus))

        zy, zx, yx = cross(0, 1), cross(0, 2), cross(1, 2)
        squared = gx**2 + gy**2 + gz**2
        numerator = (
            xx * (gy**2 + gz**2)
            + yy * (gx**2 + gz**2)
            + zz * (gx**2 + gy**2)
            - 2 * (gx * gy * yx + gx * gz * zx + gy * gz * zy)
        )
        speed = np.divide(
            numerator, squared, out=np.zeros_like(numerator), where=squared > 1e-9
        )

        length = np.sqrt(np.where(squared > 0, squared, 1))
        if itk_release:
            polar = np.arccos(np.clip(gz * radius / length, -1, 1))
            ratio = np.divide(gy, gx, out=np.zeros_like(gy), where=gx != 0)
            azimuth = np.where(gx == 0, np.pi / 2, np.arctan(ratio))
        else:
            polar = np.arccos(np.clip(gz / length, -1, 1))
            azimuth = np.arctan2(gy, gx)
        ct, st = np.cos(polar), np.sin(polar)
        cp, sp = np.cos(azimuth), np.sin(azimuth)

        def nearest(component):
            return np.floor(radius + radius * component + 0.5).astype(int) - radius

        samples = ((-st, ct * sp, ct * cp), (0 * sp, cp, -sp))
        threshold = sum(
            at(*(nearest(sign * component) for component in axis))
            for axis in samples
            for sign in (1, -1)
        )
        threshold = np.where(squared > 0, threshold / 4, 0)
        mean = sum(at(*offset) for offset in ball) / len(ball)
        gated = np.where(mean < threshold, np.maximum(speed, 0), np.minimum(speed, 0))
        values = (values + step * gated).astype(np.float32).astype(np.float64)
    return values.astype(np.float32)


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_min_max_curvature_flow_3d(radius):
    image = np.random.default_rng(3).normal(100, 20, (12, 14, 16)).astype(np.float32)
    itk = sitk.GetArrayFromImage(
        sitk.MinMaxCurvatureFlow(sitk.GetImageFromArray(image), 0.05, 3, radius)
    )
    reference = flow(image, 0.05, 3, radius, itk_release=True)
    assert np.abs(reference - itk).max() < 1e-4, "the reference itself is wrong"

    got = np.asarray(
        ritk.filter.min_max_curvature_flow(
            ritk.Image(image), time_step=0.05, iterations=3, stencil_radius=radius
        ).to_numpy()
    )
    expected = flow(image, 0.05, 3, radius, itk_release=False)
    assert np.abs(got - expected).max() < 1e-3
    assert np.abs(got - itk).max() > 1.0, "ritk still follows released ITK"
