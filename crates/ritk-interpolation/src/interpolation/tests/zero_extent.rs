//! Zero- and one-voxel extents for every interpolator (#1463).
//!
//! A zero extent on any axis used to reach the B-spline kernel's unchecked
//! coefficient reads in `Extend` mode: `mirror(i, 0)` returned `0` while the
//! coefficient buffer was empty, an out-of-bounds read from a safe API in
//! release builds. The linear, nearest and Lanczos kernels panicked on the
//! same input instead. Every interpolator now returns the background value
//! `0.0` for each query, as ITK's `ResampleImageFilter` writes
//! `DefaultPixelValue` wherever `IsInsideBuffer` fails (always, for an empty
//! buffer).

use crate::interpolation::{
    BSplineInterpolator, BoundsPolicy, LinearInterpolator, NearestNeighborInterpolator,
    SincInterpolator,
};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;

type TestBackend = MoiraiBackend;

const POLICIES: [BoundsPolicy; 2] = [BoundsPolicy::Extend, BoundsPolicy::ZeroPad];

/// Query coordinates (one value per index column): inside, on, and far
/// outside a small grid, plus non-finite values.
const COORDS: [f32; 8] = [
    0.0,
    0.3,
    1.7,
    -2.5,
    9.0,
    1.0e30,
    f32::INFINITY,
    f32::NEG_INFINITY,
];

fn sample<I: Interpolator<TestBackend>>(interp: &I, shape: &[usize], data: &[f32]) -> Vec<f32> {
    let rank = shape.len();
    let tensor = match rank {
        1 => Tensor::<f32, TestBackend>::from_slice([shape[0]], data),
        2 => Tensor::<f32, TestBackend>::from_slice([shape[0], shape[1]], data),
        3 => Tensor::<f32, TestBackend>::from_slice([shape[0], shape[1], shape[2]], data),
        _ => Tensor::<f32, TestBackend>::from_slice([shape[0], shape[1], shape[2], shape[3]], data),
    }
    .expect("test tensor is valid");
    // Every column takes every coordinate in turn, rotated so no two columns
    // repeat the same pairing.
    let points: Vec<f32> = (0..COORDS.len())
        .flat_map(|p| (0..rank).map(move |axis| COORDS[(p + 3 * axis) % COORDS.len()]))
        .collect();
    let indices = Tensor::<f32, TestBackend>::from_slice([COORDS.len(), rank], &points)
        .expect("index tensor is valid");
    interp
        .interpolate(&tensor, indices)
        .to_contiguous()
        .expect("host")
        .as_slice()
        .to_vec()
}

/// Shapes of `rank` with a zero extent on exactly one axis; the other axes are 3.
fn zero_extent_shapes(rank: usize) -> impl Iterator<Item = Vec<usize>> {
    (0..rank).map(move |zero_axis| {
        (0..rank)
            .map(|axis| if axis == zero_axis { 0 } else { 3 })
            .collect()
    })
}

fn assert_background(kernel: &str, shape: &[usize], policy: &str, out: &[f32]) {
    assert_eq!(
        out.len(),
        COORDS.len(),
        "{kernel} {policy} {shape:?}: length"
    );
    assert!(
        out.iter().all(|&v| v == 0.0),
        "{kernel} {policy} {shape:?}: every query on an empty image must be 0.0, got {out:?}"
    );
}

#[test]
fn bspline_zero_extent_returns_background_on_every_axis_and_policy() {
    for rank in [2, 3] {
        for shape in zero_extent_shapes(rank) {
            for policy in POLICIES {
                let interp = BSplineInterpolator::new().with_bounds_policy(policy);
                let out = sample(&interp, &shape, &[]);
                assert_background("BSpline", &shape, &format!("{policy:?}"), &out);
            }
        }
    }
}

#[test]
fn linear_zero_extent_returns_background_on_every_axis_and_policy() {
    for rank in 1..=4 {
        for shape in zero_extent_shapes(rank) {
            for policy in POLICIES {
                let interp = LinearInterpolator::new().with_bounds_policy(policy);
                let out = sample(&interp, &shape, &[]);
                assert_background("Linear", &shape, &format!("{policy:?}"), &out);
            }
        }
    }
}

#[test]
fn nearest_zero_extent_returns_background_on_every_axis_and_policy() {
    for rank in 1..=4 {
        for shape in zero_extent_shapes(rank) {
            for policy in POLICIES {
                let interp = NearestNeighborInterpolator::new().with_bounds_policy(policy);
                let out = sample(&interp, &shape, &[]);
                assert_background("Nearest", &shape, &format!("{policy:?}"), &out);
            }
        }
    }
}

/// Lanczos has no bounds policy; it clamps taps, which panicked on
/// `clamp(0, -1)` for an empty axis.
#[test]
fn lanczos_zero_extent_returns_background_on_every_axis() {
    for rank in [2, 3] {
        for shape in zero_extent_shapes(rank) {
            let out = sample(&SincInterpolator::new(), &shape, &[]);
            assert_background("Lanczos3", &shape, "clamp", &out);
        }
    }
}

/// The exact reproduction from #1463: 64 unchecked reads on an empty buffer
/// in release (a `debug_assert!` panic in debug). Now one background sample.
#[test]
fn bspline_extend_issue_1463_reproduction_returns_zero() {
    let data = Tensor::<f32, TestBackend>::from_slice([0, 4, 4], &[]).expect("valid");
    let indices = Tensor::<f32, TestBackend>::from_slice([1, 3], &[0.3, 0.2, 0.1]).expect("valid");
    let out = BSplineInterpolator::new().interpolate(&data, indices);
    assert_eq!(out.to_contiguous().expect("host").as_slice(), &[0.0]);
}

/// A single voxel is a constant image: every finite query reconstructs it in
/// `Extend` mode (all mirrored taps hit index 0, and the cubic B-spline
/// weights are a partition of unity), and `ZeroPad` keeps only its footprint.
#[test]
fn bspline_one_voxel_extent_is_constant_extend_and_footprint_zero_pad() {
    let value = 7.5f32;
    for shape in [vec![1, 1], vec![1, 1, 1]] {
        let rank = shape.len();
        let extend = sample(&BSplineInterpolator::new(), &shape, &[value]);
        let zero_pad = sample(&BSplineInterpolator::new_zero_pad(), &shape, &[value]);
        for (p, (&e, &z)) in extend.iter().zip(&zero_pad).enumerate() {
            let coords: Vec<f32> = (0..rank)
                .map(|axis| COORDS[(p + 3 * axis) % COORDS.len()])
                .collect();
            if coords.iter().all(|c| c.abs() < 1.0e6) {
                assert!(
                    (e - value).abs() < 1e-5,
                    "Extend {shape:?} at {coords:?}: want {value}, got {e}"
                );
            } else {
                // Huge or infinite coordinates must not overflow the tap
                // arithmetic; their weights vanish.
                assert!(e.is_finite(), "Extend {shape:?} at {coords:?}: got {e}");
            }
            let inside = coords.iter().all(|&c| (-0.5..0.5).contains(&c));
            let want = if inside { value } else { 0.0 };
            assert!(
                (z - want).abs() < 1e-5,
                "ZeroPad {shape:?} at {coords:?}: want {want}, got {z}"
            );
        }
    }
}

/// The other kernels on a single voxel: `Extend` clamps every query to it,
/// `ZeroPad` keeps only the voxel footprint `[-0.5, 0.5)`.
#[test]
fn linear_and_nearest_one_voxel_extent() {
    let value = -3.0f32;
    for rank in 1..=4 {
        let shape = vec![1; rank];
        for policy in POLICIES {
            let linear = sample(
                &LinearInterpolator::new().with_bounds_policy(policy),
                &shape,
                &[value],
            );
            let nearest = sample(
                &NearestNeighborInterpolator::new().with_bounds_policy(policy),
                &shape,
                &[value],
            );
            for p in 0..COORDS.len() {
                let coords: Vec<f32> = (0..rank)
                    .map(|axis| COORDS[(p + 3 * axis) % COORDS.len()])
                    .collect();
                let inside = coords.iter().all(|&c| (-0.5..0.5).contains(&c));
                let want = if policy == BoundsPolicy::Extend || inside {
                    value
                } else {
                    0.0
                };
                // An infinite coordinate makes the linear fraction NaN; that
                // is a separate edge from the extent and is not asserted here.
                if coords.iter().all(|c| c.is_finite()) {
                    assert_eq!(linear[p], want, "Linear {policy:?} {shape:?} at {coords:?}");
                }
                assert_eq!(
                    nearest[p], want,
                    "Nearest {policy:?} {shape:?} at {coords:?}"
                );
            }
        }
    }
}

/// Lanczos on a single voxel: integer queries reproduce it (the kernel is a
/// delta at the integers) and huge or infinite queries no longer overflow the
/// tap arithmetic in debug builds.
#[test]
fn lanczos_one_voxel_extent() {
    let value = 2.25f32;
    for shape in [vec![1, 1], vec![1, 1, 1]] {
        let rank = shape.len();
        let out = sample(&SincInterpolator::new(), &shape, &[value]);
        for (p, &v) in out.iter().enumerate() {
            let coords: Vec<f32> = (0..rank)
                .map(|axis| COORDS[(p + 3 * axis) % COORDS.len()])
                .collect();
            assert!(v.is_finite(), "Lanczos3 {shape:?} at {coords:?}: got {v}");
            if coords.iter().all(|c| c.abs() < 1.0e6 && c.fract() == 0.0) {
                assert!(
                    (v - value).abs() < 1e-5,
                    "Lanczos3 {shape:?} at {coords:?}: want {value}, got {v}"
                );
            }
        }
    }
}
