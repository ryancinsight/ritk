#![expect(clippy::print_stdout, reason = "ratchet RITK-LINT-1")]
use super::*;
use coeus_core::{FloatElement, MoiraiBackend};
use coeus_tensor::Tensor;

type TestBackend = MoiraiBackend;

#[test]
fn test_bspline_volumetric() {
    // Create a simple 3D volume: shape [2, 2, 2] row-major.
    let data = Tensor::<f32, TestBackend>::from_slice(
        [2, 2, 2],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .expect("test tensor is valid");

    let interpolator = BSplineInterpolator::new();

    // Test at exact grid point
    let indices = Tensor::<f32, TestBackend>::from_slice([1, 3], &[0.0, 0.0, 0.0])
        .expect("test tensor is valid");
    let result = interpolator.interpolate(&data, indices);
    let val = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];

    // Value should be within reasonable range (cubic B-spline center coefficient is 2/3)
    assert!(
        (0.0..=8.0).contains(&val),
        "Interpolated value {} out of range",
        val
    );

    // Test at interpolated point
    let indices = Tensor::<f32, TestBackend>::from_slice([1, 3], &[0.5, 0.5, 0.5])
        .expect("test tensor is valid");
    let result = interpolator.interpolate(&data, indices);
    let val = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];

    // Value should be between min and max
    assert!(
        (0.0..=8.0).contains(&val),
        "Interpolated value {} out of range",
        val
    );
}

#[test]
fn test_bspline_planar() {
    // Create a simple 2D image: shape [2, 2] row-major.
    let data = Tensor::<f32, TestBackend>::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
        .expect("test tensor is valid");

    let interpolator = BSplineInterpolator::new();

    // Test at exact grid point
    let indices =
        Tensor::<f32, TestBackend>::from_slice([1, 2], &[0.0, 0.0]).expect("test tensor is valid");
    let result = interpolator.interpolate(&data, indices);
    let val = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];

    // Value should be within reasonable range
    assert!(
        (0.0..=5.0).contains(&val),
        "Interpolated value {} out of range",
        val
    );
}

#[test]
fn test_bspline_basis() {
    // Test B-Spline basis properties
    assert!((cubic_bspline(0.0) - 2.0 / 3.0).abs() < 1e-6);
    assert!(cubic_bspline(1.0) > 0.0);
    assert_eq!(cubic_bspline(2.0), 0.0);
    assert_eq!(cubic_bspline(-2.0), 0.0);
    assert_eq!(cubic_bspline(3.0), 0.0);
    // Symmetry
    assert!((cubic_bspline(0.5) - cubic_bspline(-0.5)).abs() < 1e-6);
}

// ---- zero_pad tests ------------------------------------------------

#[test]
fn test_bspline_zero_pad_volumetric_oob_returns_zero() {
    let data = Tensor::<f32, TestBackend>::from_slice(
        [2, 2, 2],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .expect("test tensor is valid");
    let interp = BSplineInterpolator::new_zero_pad();

    // Clearly out-of-bounds queries in each direction.
    let oob = Tensor::<f32, TestBackend>::from_slice(
        [4, 3],
        &[
            -5.0, 0.0, 0.0, // dim0 OOB negative
            10.0, 0.0, 0.0, // dim0 OOB positive
            0.0, -5.0, 0.0, // dim1 OOB
            0.0, 0.0, 10.0, // dim2 OOB
        ],
    )
    .expect("test tensor is valid");

    let result = interp.interpolate(&data, oob);
    let s = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .to_vec();
    for (i, v) in s.iter().enumerate() {
        assert!(
            v.abs() < 1e-6,
            "OOB 3D sample {} should give 0.0, got {}",
            i,
            v
        );
    }
}

#[test]
fn test_bspline_zero_pad_volumetric_inbounds_matches_no_pad() {
    // When the 4-tap support is fully in-bounds, zero-pad and mirror boundary
    // must agree (no boundary taps are reached). The query must therefore sit at
    // least one voxel from every edge — on a 4³ volume, (1.5,1.5,1.5) has support
    // taps {0,1,2,3} along each axis, all in-bounds.
    let n = 4usize;
    let mut data_vec = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                data_vec.push((i * 16 + j * 4 + k) as f32);
            }
        }
    }
    let data =
        Tensor::<f32, TestBackend>::from_slice([n, n, n], &data_vec).expect("test tensor is valid");

    let interp_pad = BSplineInterpolator::new_zero_pad();
    let interp_nop = BSplineInterpolator::new();

    let pt = Tensor::<f32, TestBackend>::from_slice([1, 3], &[1.5, 1.5, 1.5])
        .expect("test tensor is valid");

    let val_pad = interp_pad
        .interpolate(&data, pt.clone())
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];
    let val_nop = interp_nop
        .interpolate(&data, pt)
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];

    assert!(
        (val_pad - val_nop).abs() < 1e-5,
        "In-bounds zero_pad {} vs no-pad {} should match",
        val_pad,
        val_nop
    );
    assert!(
        (0.0..=63.0).contains(&val_pad),
        "In-bounds value {} out of range",
        val_pad
    );
}

#[test]
fn test_bspline_zero_pad_planar_oob_returns_zero() {
    let data = Tensor::<f32, TestBackend>::from_slice([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .expect("test tensor is valid");
    let interp = BSplineInterpolator::new_zero_pad();

    // OOB in both dimensions.
    let oob = Tensor::<f32, TestBackend>::from_slice(
        [4, 2],
        &[-1.0, 0.0, 0.0, -1.0, 10.0, 0.0, 0.0, 10.0],
    )
    .expect("test tensor is valid");

    let result = interp.interpolate(&data, oob);
    let s = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .to_vec();
    for (i, v) in s.iter().enumerate() {
        assert!(
            v.abs() < 1e-6,
            "OOB 2D sample {} should give 0.0, got {}",
            i,
            v
        );
    }
}

#[test]
fn test_bspline_no_zero_pad_oob_gives_finite_value() {
    // Without zero_pad, a query just outside the boundary should still
    // produce a finite (non-panic) value thanks to weight renormalization
    // of the in-bounds neighborhood samples.
    let data = Tensor::<f32, TestBackend>::from_slice(
        [2, 2, 2],
        &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    )
    .expect("test tensor is valid");
    let interp = BSplineInterpolator::new(); // zero_pad = false

    // Query just outside: floor(-0.1) = -1 (OOB in dim0).
    let pt = Tensor::<f32, TestBackend>::from_slice([1, 3], &[-0.1, 0.5, 0.5])
        .expect("test tensor is valid");
    let val = interp
        .interpolate(&data, pt)
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];
    assert!(
        val.is_finite(),
        "No-zero-pad OOB should return finite value, got {}",
        val
    );
}

#[test]
fn test_bspline_with_zero_pad_builder() {
    let interp = BSplineInterpolator::new().with_bounds_policy(BoundsPolicy::ZeroPad);
    assert_eq!(interp.bounds_policy, BoundsPolicy::ZeroPad);
    let interp2 = BSplineInterpolator::new_zero_pad().with_bounds_policy(BoundsPolicy::Extend);
    assert_eq!(interp2.bounds_policy, BoundsPolicy::Extend);
}

// ---- batch correctness + performance smoke tests -------------------------

/// Batched interpolation of interior integer grid points on a linear ramp.
/// B-spline without pre-filtering reproduces linear fields exactly when all
/// 4 support samples in each axis are in-bounds (coord >= 1).
#[test]
fn test_bspline_volumetric_batch_correctness() {
    let n = 8usize;
    let mut data_vec: Vec<f32> = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                data_vec.push((i + j + k) as f32);
            }
        }
    }
    let data =
        Tensor::<f32, TestBackend>::from_slice([n, n, n], &data_vec).expect("test tensor is valid");
    let interp = BSplineInterpolator::new();

    // Interior coords only (c >= 1) to avoid boundary renormalization.
    let test_coords: &[(usize, usize, usize)] =
        &[(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (3, 3, 3)];
    let mut pts: Vec<f32> = Vec::new();
    for &(i, j, k) in test_coords {
        pts.extend_from_slice(&[i as f32, j as f32, k as f32]);
    }
    let n_pts = test_coords.len();
    let indices =
        Tensor::<f32, TestBackend>::from_slice([n_pts, 3], &pts).expect("test tensor is valid");

    let result = interp.interpolate(&data, indices);
    let vals = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .to_vec();
    for (idx, &(i, j, k)) in test_coords.iter().enumerate() {
        let expected = (i + j + k) as f32;
        assert!(
            (vals[idx] - expected).abs() < 1e-3,
            "At ({},{},{}) expected {}, got {}",
            i,
            j,
            k,
            expected,
            vals[idx]
        );
    }
}

/// 2D version of the linear ramp batch test.
#[test]
fn test_bspline_planar_batch_correctness() {
    let n = 6usize;
    let mut data_vec: Vec<f32> = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            data_vec.push((i + j) as f32);
        }
    }
    let data =
        Tensor::<f32, TestBackend>::from_slice([n, n], &data_vec).expect("test tensor is valid");
    let interp = BSplineInterpolator::new();

    // Interior coords only (c >= 1).
    let test_coords: &[(usize, usize)] = &[(1, 1), (2, 1), (1, 2), (2, 3)];
    let mut pts: Vec<f32> = Vec::new();
    for &(i, j) in test_coords {
        pts.extend_from_slice(&[i as f32, j as f32]);
    }
    let n_pts = test_coords.len();
    let indices =
        Tensor::<f32, TestBackend>::from_slice([n_pts, 2], &pts).expect("test tensor is valid");

    let result = interp.interpolate(&data, indices);
    let vals = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .to_vec();
    for (idx, &(i, j)) in test_coords.iter().enumerate() {
        let expected = (i + j) as f32;
        assert!(
            (vals[idx] - expected).abs() < 1e-3,
            "At ({},{}) expected {}, got {}",
            i,
            j,
            expected,
            vals[idx]
        );
    }
}

/// Prefiltered B-spline interpolation reproduces the sample values exactly at
/// integer grid points — the defining property of *interpolation*.
#[test]
fn test_bspline_reproduces_grid_values_volumetric() {
    let (d0, d1, d2) = (5usize, 4usize, 6usize); // [z, y, x], all distinct
    let mut data_vec = vec![0.0f32; d0 * d1 * d2];
    for a0 in 0..d0 {
        for a1 in 0..d1 {
            for a2 in 0..d2 {
                // Non-separable, asymmetric field.
                data_vec[a0 * d1 * d2 + a1 * d2 + a2] =
                    (a0 as f32) * 7.0 + (a1 as f32) * 13.0 - (a2 as f32) * 3.0 + (a0 * a2) as f32;
            }
        }
    }
    let data = Tensor::<f32, TestBackend>::from_slice([d0, d1, d2], &data_vec)
        .expect("test tensor is valid");
    let interp = BSplineInterpolator::new();

    // Query every interior grid point; coords are [x, y, z] = [a2, a1, a0].
    let mut pts = Vec::new();
    let mut expected = Vec::new();
    for a0 in 0..d0 {
        for a1 in 0..d1 {
            for a2 in 0..d2 {
                pts.extend_from_slice(&[a2 as f32, a1 as f32, a0 as f32]);
                expected.push(data_vec[a0 * d1 * d2 + a1 * d2 + a2]);
            }
        }
    }
    let n_pts = expected.len();
    let indices =
        Tensor::<f32, TestBackend>::from_slice([n_pts, 3], &pts).expect("test tensor is valid");
    let vals = interp
        .interpolate(&data, indices)
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .to_vec();
    for (i, (&got, &want)) in vals.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 2e-3,
            "grid reproduction at flat {i}: got {got}, want {want}"
        );
    }
}

/// Regression for the x↔z axis transpose: a z = 1 (2-D promoted) volume must
/// interpolate within its single plane, reproducing the in-plane samples.
#[test]
fn test_bspline_z1_anisotropic_plane() {
    let (d0, d1, d2) = (1usize, 4usize, 5usize); // z = 1
    let mut data_vec = vec![0.0f32; d0 * d1 * d2];
    for a1 in 0..d1 {
        for a2 in 0..d2 {
            data_vec[a1 * d2 + a2] = (a1 * 10 + a2) as f32 + 1.0;
        }
    }
    let data = Tensor::<f32, TestBackend>::from_slice([d0, d1, d2], &data_vec)
        .expect("test tensor is valid");
    let interp = BSplineInterpolator::new();

    for a1 in 0..d1 {
        for a2 in 0..d2 {
            let (x, y) = (f32::from_count(a2), f32::from_count(a1));
            let pt = Tensor::<f32, TestBackend>::from_slice([1, 3], &[x, y, 0.0])
                .expect("test tensor is valid");
            let v = interp
                .interpolate(&data, pt)
                .to_contiguous()
                .expect("test tensor is valid")
                .as_slice()[0];
            let want = data_vec[a1 * d2 + a2];
            assert!(
                (v - want).abs() < 2e-3,
                "z=1 reproduction at (y={a1}, x={a2}): got {v}, want {want}"
            );
        }
    }
}

/// Empty index batch must return an empty tensor without panic.
#[test]
fn test_bspline_empty_indices() {
    let data = Tensor::<f32, TestBackend>::from_slice(
        [2, 2, 2],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .expect("test tensor is valid");
    let interp = BSplineInterpolator::new();
    let indices =
        Tensor::<f32, TestBackend>::from_slice([0, 3], &[]).expect("test tensor is valid");
    let result = interp.interpolate(&data, indices);
    assert_eq!(result.shape()[0], 0);
}

/// Performance regression guard — 1000 points on a 64³ volume must complete
/// in under 5 s in debug mode.
#[test]
#[ignore = "performance measurement; run explicitly"]
fn test_bspline_volumetric_perf_regression() {
    use std::time::Instant;

    let n = 64usize;
    let mut data_vec: Vec<f32> = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                data_vec.push((i + j + k) as f32);
            }
        }
    }
    let data =
        Tensor::<f32, TestBackend>::from_slice([n, n, n], &data_vec).expect("test tensor is valid");

    // Build 1000 random-ish interior points.
    let n_pts = 1000usize;
    let mut pts: Vec<f32> = Vec::with_capacity(n_pts * 3);
    for p in 0..n_pts {
        let c = (p % (n - 2) + 1) as f32;
        pts.extend_from_slice(&[c, c, c]);
    }
    let indices =
        Tensor::<f32, TestBackend>::from_slice([n_pts, 3], &pts).expect("test tensor is valid");

    let interp = BSplineInterpolator::new();
    let t0 = Instant::now();
    let result = interp.interpolate(&data, indices);
    let elapsed = t0.elapsed();

    // Consume result to prevent dead-code elimination.
    let sum: f32 = result
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()
        .iter()
        .sum();
    println!(
        "1000-point 64³ BSpline (debug): {:.3}s sum={sum:.1}",
        elapsed.as_secs_f32()
    );
    assert!(
        elapsed.as_secs_f32() < 5.0,
        "BSpline 1000-pt 64³ took {:.2}s (regression threshold: 5s in debug mode)",
        elapsed.as_secs_f32()
    );
}

#[test]
fn test_print_cthead() {
    let (d0, d1, d2) = (1usize, 256, 256);
    let mut data_vec = vec![0.0f32; d0 * d1 * d2];
    data_vec[128 * 256 + 128] = 255.0;
    let data = Tensor::<f32, TestBackend>::from_slice([d0, d1, d2], &data_vec)
        .expect("test tensor is valid");
    let interp = BSplineInterpolator::new();
    let pt = Tensor::<f32, TestBackend>::from_slice([1, 3], &[128.0, 128.0, 0.0])
        .expect("test tensor is valid");
    let val = interp
        .interpolate(&data, pt)
        .to_contiguous()
        .expect("test tensor is valid")
        .as_slice()[0];
    println!("Interpolated center value: {}", val);
}

/// Regression for #1168: ZeroPad must reconstruct in-bounds samples exactly as
/// Extend does. The support taps are mirrored under the same boundary rule the
/// prefilter was solved for; dropping them attenuated edge samples by up to
/// (5/6)^3 ≈ 0.579 at a 3-D corner of a constant image.
#[test]
fn test_bspline_zero_pad_reproduces_edge_and_corner_samples() {
    let n = 5usize;
    let constant = Tensor::<f32, TestBackend>::from_slice([n, n, n], &vec![1.0f32; n * n * n])
        .expect("test tensor is valid");
    let last = (n - 1) as f32;
    let queries = [
        [0.0, 0.0, 0.0],
        [last, last, last],
        [0.0, 2.0, last],
        [0.5, 0.5, 0.5],
    ];
    let flat: Vec<f32> = queries.iter().flatten().copied().collect();
    let idx = Tensor::<f32, TestBackend>::from_slice([queries.len(), 3], &flat)
        .expect("test tensor is valid");
    let out = BSplineInterpolator::new_zero_pad().interpolate(&constant, idx);
    for (q, v) in queries
        .iter()
        .zip(out.to_contiguous().expect("host").as_slice())
    {
        assert!(
            (v - 1.0).abs() < 1e-5,
            "constant volume at {q:?} must reconstruct 1.0 in ZeroPad mode, got {v}"
        );
    }

    // Non-constant data: every grid point must match Extend mode (and the sample).
    let mut ramp = Vec::with_capacity(n * n * n);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                ramp.push((z * 25 + y * 5 + x) as f32 + ((x * 7 + y * 3) % 4) as f32);
            }
        }
    }
    let data =
        Tensor::<f32, TestBackend>::from_slice([n, n, n], &ramp).expect("test tensor is valid");
    let mut grid = Vec::new();
    for z in [0usize, n - 1] {
        for y in [0usize, n - 1] {
            for x in [0usize, n - 1] {
                grid.extend_from_slice(&[x as f32, y as f32, z as f32]);
            }
        }
    }
    let count = grid.len() / 3;
    let idx = Tensor::<f32, TestBackend>::from_slice([count, 3], &grid).expect("valid");
    let pad = BSplineInterpolator::new_zero_pad().interpolate(&data, idx.clone());
    let ext = BSplineInterpolator::new().interpolate(&data, idx);
    let pad = pad.to_contiguous().expect("host");
    let ext = ext.to_contiguous().expect("host");
    for (i, (p, e)) in pad.as_slice().iter().zip(ext.as_slice()).enumerate() {
        let (x, y, z) = (
            grid[3 * i] as usize,
            grid[3 * i + 1] as usize,
            grid[3 * i + 2] as usize,
        );
        let sample = ramp[z * n * n + y * n + x];
        assert!(
            (p - e).abs() < 1e-4,
            "corner {i}: ZeroPad {p} vs Extend {e}"
        );
        assert!(
            (p - sample).abs() < 1e-3,
            "corner {i}: ZeroPad {p} vs sample {sample}"
        );
    }

    // 2-D path.
    let plane = Tensor::<f32, TestBackend>::from_slice([n, n], &vec![1.0f32; n * n])
        .expect("test tensor is valid");
    let idx = Tensor::<f32, TestBackend>::from_slice([2, 2], &[0.0, 0.0, last, last])
        .expect("test tensor is valid");
    let out = BSplineInterpolator::new_zero_pad().interpolate(&plane, idx);
    for v in out.to_contiguous().expect("host").as_slice() {
        assert!(
            (v - 1.0).abs() < 1e-5,
            "2-D ZeroPad corner must be 1.0, got {v}"
        );
    }
}
