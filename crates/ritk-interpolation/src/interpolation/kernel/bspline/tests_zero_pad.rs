//! ZeroPad boundary regressions for the cubic B-spline interpolator.
use super::*;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

type TestBackend = MoiraiBackend;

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
