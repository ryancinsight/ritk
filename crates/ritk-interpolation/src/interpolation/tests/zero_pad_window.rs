//! One ZeroPad in-bounds window for every kernel and the fused mask (#1169).
//!
//! ITK's `ImageFunction::IsInsideBuffer(ContinuousIndex)` accepts the voxel
//! footprint `[start - 0.5, end + 0.5)`, i.e. `[-0.5, n - 0.5)` per axis.

use crate::interpolation::shared::{compute_oob_mask, in_zero_pad_window};
use crate::interpolation::{BSplineInterpolator, LinearInterpolator, NearestNeighborInterpolator};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;

type TestBackend = MoiraiBackend;

fn sample<I: Interpolator<TestBackend>>(
    interp: &I,
    data: &Tensor<f32, TestBackend>,
    points: &[[f32; 2]],
) -> Vec<f32> {
    let flat: Vec<f32> = points.iter().flatten().copied().collect();
    let idx = Tensor::<f32, TestBackend>::from_slice([points.len(), 2], &flat).expect("valid");
    interp
        .interpolate(data, idx)
        .to_contiguous()
        .expect("host")
        .as_slice()
        .to_vec()
}

#[test]
fn predicate_is_the_itk_voxel_footprint() {
    assert!(in_zero_pad_window(-0.5, 4));
    assert!(in_zero_pad_window(-0.3, 4));
    assert!(in_zero_pad_window(3.49, 4));
    assert!(!in_zero_pad_window(-0.51, 4));
    assert!(!in_zero_pad_window(3.5, 4));
    assert!(!in_zero_pad_window(3.7, 4));
    assert!(!in_zero_pad_window(f32::NAN, 4));
    assert!(!in_zero_pad_window(f32::INFINITY, 4));
}

#[test]
fn all_zero_pad_kernels_and_the_mask_agree_at_the_half_voxel_margins() {
    // 4 x 4 image of 5.0 so every in-window sample is exactly 5.
    let n = 4usize;
    let data = Tensor::<f32, TestBackend>::from_slice([n, n], &vec![5.0f32; n * n]).expect("valid");
    // [x, y] innermost-first. Expected in/out per ITK's IsInsideBuffer.
    let cases: [([f32; 2], bool); 6] = [
        ([-0.3, 1.0], true),
        ([1.0, -0.3], true),
        ([n as f32 - 0.7, 1.0], true),
        ([n as f32 - 0.3, 1.0], false),
        ([1.0, n as f32 - 0.3], false),
        ([-0.7, 1.0], false),
    ];
    let points: Vec<[f32; 2]> = cases.iter().map(|(p, _)| *p).collect();

    let linear = sample(&LinearInterpolator::new_zero_pad(), &data, &points);
    let nearest = sample(&NearestNeighborInterpolator::new_zero_pad(), &data, &points);
    let bspline = sample(&BSplineInterpolator::new_zero_pad(), &data, &points);

    let flat: Vec<f32> = points.iter().flatten().copied().collect();
    let idx = Tensor::<f32, TestBackend>::from_slice([points.len(), 2], &flat).expect("valid");
    let mask = compute_oob_mask(&idx, &[n, n]);
    let mask = mask.to_contiguous().expect("host").as_slice().to_vec();

    for (i, (point, inside)) in cases.iter().enumerate() {
        let expected = if *inside { 5.0 } else { 0.0 };
        for (name, value) in [
            ("linear", linear[i]),
            ("nearest", nearest[i]),
            ("bspline", bspline[i]),
        ] {
            assert!(
                (value - expected).abs() < 1e-4,
                "{name} at {point:?}: expected {expected}, got {value}"
            );
        }
        assert_eq!(
            mask[i],
            if *inside { 1.0 } else { 0.0 },
            "mask at {point:?}"
        );
    }
}
