"""Compare RITK's default metric and registration drivers with SimpleITK 2.5.

cargo build --release -p ritk-registration --example mattes_overlap
python scripts/validate_mattes_overlap.py target/release/examples/mattes_overlap
"""

import argparse
import math
import subprocess

import numpy as np
import SimpleITK as sitk


def phantom(x, y, z):
    # Neither library's resampler defines the reference translation.
    return (
        100 * np.exp(-((x - 7) ** 2 / 13 + (y - 6) ** 2 / 9 + (z - 5) ** 2 / 10))
        + 70 * np.exp(-((x - 15) ** 2 / 12 + (y - 10) ** 2 / 14 + (z - 7) ** 2 / 6))
        + 3 * np.sin(0.45 * x + 0.62 * y - 0.47 * z)
        + 0.8 * y
    )


def translation_case():
    z, y, x = np.indices((13, 17, 23), dtype=np.float64)
    offsets = [
        (0.0, 0.0, 0.0),
        (-0.5, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (1.25, 0.0, 0.0),
        (0.33, 0.72, -1.17),
        (-1.375, 2.25, 0.75),
    ]
    probes = [np.column_stack((np.eye(3), t)) for t in offsets]
    return phantom(x, y, z), phantom(x - 1.25, y, z), probes, probes[3]


def shear_case():
    # Recreate the original nearest-neighbor, zero-filled #1699 fixture.
    # These input zeros are real samples. Only mapped positions outside the
    # moving field of view should be excluded from registration.
    z, y, x = np.indices((12, 12, 12))
    fixed = 127.5 + 40 * (
        np.sin(2 * np.pi * (z + 9) / 37)
        + np.sin(2 * np.pi * (y + 10) / 41)
        + np.sin(2 * np.pi * (x + 11) / 43)
    )
    source = x + np.rint(0.2 * y).astype(int)
    moving = np.where(source < 12, fixed[z, y, np.minimum(source, 11)], 0.0)
    probes = [np.eye(3, 4) for _ in range(3)]
    probes[1][0, 1], probes[2][0, 1] = -0.1, -0.2
    return fixed, moving, probes, probes[2]


def method(transform):
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetInitialTransform(transform)
    return reg


def reference(case, fixed, moving, probes):
    scores = []
    for matrix in probes:
        transform = sitk.AffineTransform(3)
        transform.SetMatrix(matrix[:, :3].ravel().tolist())
        transform.SetTranslation(matrix[:, 3].tolist())
        reg = method(transform)
        # Execute a one-point search to retain the valid-point counter.
        reg.SetOptimizerAsExhaustive([0] * 12)
        reg.Execute(fixed, moving)
        # ITK minimizes the negative of raw MI in nats.
        scores.append((reg.GetMetricNumberOfValidPoints(), -reg.GetMetricValue()))
        print(f"SimpleITK {case} valid={scores[-1][0]} MI={scores[-1][1]:.15g}")
    if case == "translation":
        reg = method(sitk.TranslationTransform(3))
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=0.25, minStep=0.0001, numberOfIterations=100
        )
        result = np.column_stack((np.eye(3), reg.Execute(fixed, moving).GetParameters()))
    else:
        # Independent 1D search over xy shear. RITK must recover this same
        # transform with all 12 affine parameters free, including scale.
        reg = method(sitk.AffineTransform(3))
        steps = [0] * 12
        steps[1] = 2
        reg.SetOptimizerAsExhaustive(steps, stepLength=0.1)
        params = reg.Execute(fixed, moving).GetParameters()
        result = np.column_stack((np.reshape(params[:9], (3, 3)), params[9:]))
    print(f"SimpleITK recovered {result}")
    return scores, result


def affine_gradient(fixed, moving, probe):
    """Differentiate the independent ITK cost away from knots and support changes."""
    def score(matrix):
        transform = sitk.AffineTransform(3)
        transform.SetMatrix(matrix[:, :3].ravel().tolist())
        transform.SetTranslation(matrix[:, 3].tolist())
        return -method(transform).MetricEvaluate(fixed, moving)

    def central(step):
        directions = np.eye(12).reshape(12, 3, 4)
        return np.array([
            (score(probe + step * d) - score(probe - step * d)) / (2 * step)
            for d in directions
        ])

    coarse = central(2e-6)
    fine = central(1e-6)
    np.testing.assert_allclose(fine, coarse, atol=3e-7, rtol=1e-6)
    print(f"SimpleITK affine central differences {fine}")
    return fine


def compare(binary, case, fixture, tolerance):
    fixed, moving, probes, truth = fixture
    scores, expected_transform = reference(
        case, sitk.GetImageFromArray(fixed), sitk.GetImageFromArray(moving), probes
    )
    np.testing.assert_allclose(expected_transform, truth, atol=tolerance, rtol=0)
    if case == "translation":
        gradient = affine_gradient(
            sitk.GetImageFromArray(fixed), sitk.GetImageFromArray(moving), probes[4]
        )
    if binary is None:
        return

    data = np.concatenate((fixed.ravel(), moving.ravel(), np.ravel(probes)))
    result = subprocess.run(
        [binary, case],
        input=" ".join(map(str, data)),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = result.stdout.splitlines()
    if len(rows) != len(scores) + 1:
        raise ValueError(f"unexpected RITK output {rows}")
    for matrix, (valid, expected), row in zip(probes, scores, rows[:-1]):
        count, value, *partial = row.split()
        if case == "translation" and np.array_equal(matrix, probes[4]):
            analytic = np.asarray(partial, dtype=float)
            np.testing.assert_allclose(analytic, gradient, atol=3e-7, rtol=1e-6)
            print(f"RITK max gradient error {np.max(np.abs(analytic - gradient)):.6g}")
        print(f"RITK {case} valid={count} MI={value}")
        if int(count) != valid or not math.isclose(float(value), expected, rel_tol=1e-9):
            raise ValueError(f"{matrix} expected {(valid, expected)}, got {row}")
    recovered = np.array(rows[-1].split(), dtype=float).reshape(3, 4)
    print(f"RITK recovered {recovered}")
    np.testing.assert_allclose(recovered, truth, atol=tolerance, rtol=0)
    np.testing.assert_allclose(recovered, expected_transform, atol=tolerance, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("binary", nargs="?")
    mode.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    print(sitk.Version())
    compare(args.binary, "translation", translation_case(), 0.05)
    compare(args.binary, "shear", shear_case(), 0.025)


if __name__ == "__main__":
    main()
