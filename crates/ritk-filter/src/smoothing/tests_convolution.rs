//! Unit tests for [`SpatialConvolutionFilter`].

use crate::smoothing::SpatialConvolutionFilter;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};

type B = coeus_core::SequentialBackend;

fn make_image(vals: &[f32], dims: [usize; 3]) -> Image<f32, B, 3> {
    let tensor =
        ritk_image::tensor::Tensor::<f32, B>::from_slice(dims, vals).expect("test tensor is valid");
    Image::new(
        tensor,
        Point::new([1.1, 2.2, 3.3]),
        Spacing::new([0.5, 0.5, 0.5]),
        Direction::identity(),
    )
    .expect("invariant: fixture tensor has the declared rank")
}

#[test]
fn identity_kernel_is_noop() {
    let vals: Vec<f32> = (0..27).map(|i| i as f32).collect();
    let img = make_image(&vals, [3, 3, 3]);

    // Identity kernel size 3x3x3: all zeros except centre (1, 1, 1) = 1.0
    let mut kernel = vec![0.0_f32; 27];
    kernel[13] = 1.0;

    let filter = SpatialConvolutionFilter::new(kernel, [3, 3, 3])
        .expect("infallible: validated precondition");
    let out = filter
        .apply(&img)
        .expect("infallible: validated precondition");

    let (res, _) = ritk_tensor_ops::extract_vec(&out).expect("infallible: validated precondition");
    assert_eq!(res, vals);
    assert_eq!(out.origin().to_array(), [1.1, 2.2, 3.3]);
}

#[test]
fn box_blur_correct() {
    // 3x3x3 image with a single 1.0 at centre
    let mut vals = vec![0.0_f32; 27];
    vals[13] = 27.0;
    let img = make_image(&vals, [3, 3, 3]);

    // Box blur kernel (all ones)
    let kernel = vec![1.0_f32; 27];

    let filter = SpatialConvolutionFilter::new(kernel, [3, 3, 3])
        .expect("infallible: validated precondition");
    let out = filter
        .apply(&img)
        .expect("infallible: validated precondition");

    let (res, _) = ritk_tensor_ops::extract_vec(&out).expect("infallible: validated precondition");
    // Every voxel gets kernel_sum * input_val = 1 * 27 = 27.0 (due to Neumann clamping
    // clamping the single 27.0 at centre for all neighborhood evaluations)
    // Wait, let's verify exact math:
    // For output voxel (1,1,1), center is at (1,1,1). Kernel covers all input voxels exactly once.
    // Sum = 1.0 * 27.0 = 27.0.
    // For corner (0,0,0), kernel covers input voxels clamping to nearest.
    // Clamped indices: for ik in 0..3, index is clamp(0 + ik - 1, 0, 2).
    // The only source index that reaches (1,1,1) is when ik = 2.
    // So sum has one contribution from (1,1,1) (weight 1.0 * 27.0).
    // Thus all output voxels should be 27.0!
    for &val in &res {
        assert!((val - 27.0).abs() < 1e-4);
    }
}

/// Regression (#1252): ITK `ConvolutionImageFilter` flips the kernel, so the
/// impulse response of an asymmetric kernel is the kernel itself.
/// scipy `convolve(impulse, [1,2,3])` → `[.., 1, 2, 3, ..]`.
#[test]
fn asymmetric_kernel_impulse_response_is_not_mirrored() {
    let mut vals = vec![0.0_f32; 9];
    vals[4] = 1.0;
    let img = make_image(&vals, [1, 1, 9]);
    let filter = SpatialConvolutionFilter::new(vec![1.0, 2.0, 3.0], [1, 1, 3]).expect("valid");
    let (res, _) = ritk_tensor_ops::extract_vec(&filter.apply(&img).expect("apply")).expect("vec");
    assert_eq!(&res[2..7], &[0.0, 1.0, 2.0, 3.0, 0.0]);
    let native = filter
        .apply_native(&img, &B::default())
        .expect("apply_native");
    let (res_native, _) = ritk_tensor_ops::extract_vec(&native).expect("vec");
    assert_eq!(res, res_native);
}

/// Regression (#1252): a central-difference kernel `[-0.5, 0, 0.5]` convolved
/// with an increasing ramp gives `-1` (convolution), not `+1` (correlation).
#[test]
fn derivative_kernel_sign_matches_convolution() {
    let vals: Vec<f32> = (0..9).map(|i| i as f32).collect();
    let img = make_image(&vals, [1, 1, 9]);
    let filter = SpatialConvolutionFilter::new(vec![-0.5, 0.0, 0.5], [1, 1, 3]).expect("valid");
    let (res, _) = ritk_tensor_ops::extract_vec(&filter.apply(&img).expect("apply")).expect("vec");
    assert_eq!(res[4], -1.0);
}

/// Even extent (ITK pads the flipped kernel by one zero at the lower bound):
/// `out[x] = Σ_j K[j]·I[x + K/2 − j]`; for K = [1, 2] that is
/// `I[x+1] + 2·I[x]`, the same "same"-window centring as the FFT convolution.
#[test]
fn even_kernel_uses_itk_centring() {
    let mut vals = vec![0.0_f32; 7];
    vals[3] = 1.0;
    let img = make_image(&vals, [1, 1, 7]);
    let filter = SpatialConvolutionFilter::new(vec![1.0, 2.0], [1, 1, 2]).expect("valid");
    let (res, _) = ritk_tensor_ops::extract_vec(&filter.apply(&img).expect("apply")).expect("vec");
    assert_eq!(res, vec![0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0]);
}
