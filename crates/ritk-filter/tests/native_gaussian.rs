use coeus_core::SequentialBackend;
use ritk_filter::{GaussianFilter, GaussianSigma};
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};

type B = SequentialBackend;

fn make_image(data: Vec<f32>, shape: [usize; 3]) -> Image<f32, B, 3> {
    Image::from_flat_on(
        data,
        shape,
        Point::new([0.0, 0.0, 0.0]),
        Spacing::new([1.0, 1.0, 1.0]),
        Direction::identity(),
        &B::default(),
    )
    .expect("valid test image")
}

fn voxels(img: &Image<f32, B, 3>) -> Vec<f32> {
    img.data_slice().expect("contiguous test image").to_vec()
}

// ── generate_kernel ───────────────────────────────────────────────────────

/// The Gaussian kernel normalizes correctly: interior voxels of a constant image
/// are preserved under convolution.
///
/// # Derivation
/// The kernel weights sum to 1.0 by construction. For interior voxels where the
/// full kernel fits within the image, the convolution output equals the constant:
///   out(x) = Σ w_k * C = C * Σ w_k = C * 1.0 = C.
///
/// Boundary voxels receive partial kernel support under zero-padding and may
/// deviate. We test only the center voxel of a large image (size=15) where the
/// radius-3 kernel (sigma=1, radius=ceil(3*1)=3) fits fully.
#[test]
fn gaussian_kernel_sums_to_one() {
    let size = 15usize;
    let filter = GaussianFilter::<()>::new(vec![GaussianSigma::new_unchecked(1.0)]);
    let img = make_image(vec![3.0_f32; size * size * size], [size, size, size]);
    let out = filter
        .apply_native(&img, &B::default())
        .expect("gaussian apply");
    let vals = voxels(&out);
    // Center voxel index: (size/2) * size * size + (size/2) * size + (size/2)
    let cx = size / 2;
    let center_idx = cx * size * size + cx * size + cx;
    let v = vals[center_idx];
    assert!(
        (v - 3.0).abs() < 5e-3,
        "center voxel of constant image under Gaussian must stay ≈ 3.0; got {v}"
    );
}

/// A z=1 (2-D promoted) image must not be darkened: the degenerate z-axis is
/// skipped, so an in-plane constant stays constant rather than being scaled by
/// the Gaussian kernel's centre weight (≈0.2) from convolving length-1 z with
/// zero padding.
#[test]
fn z1_image_constant_preserved() {
    let size = 15usize;
    let filter = GaussianFilter::<()>::new(vec![
        GaussianSigma::new_unchecked(2.0),
        GaussianSigma::new_unchecked(2.0),
        GaussianSigma::new_unchecked(2.0),
    ]);
    let img = make_image(vec![50.0_f32; size * size], [1, size, size]);
    let out = filter
        .apply_native(&img, &B::default())
        .expect("gaussian apply");
    let vals = voxels(&out);
    let cx = size / 2;
    let center = cx * size + cx;
    assert!(
        (vals[center] - 50.0).abs() < 0.5,
        "z=1 constant must stay ≈ 50.0 (degenerate z-axis skipped); got {}",
        vals[center]
    );
}

/// Zero sigma must skip smoothing (output identical to input).
///
/// # Derivation
/// The implementation has `if sigma <= 1e-6 { continue; }` which bypasses the
/// convolution entirely. The output tensor must be identical to the input.
#[test]
fn zero_sigma_skips_smoothing() {
    let filter = GaussianFilter::<()>::new(vec![GaussianSigma::new_unchecked(1e-9)]);
    let data = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let img = make_image(data.clone(), [2, 2, 2]);
    let out = filter
        .apply_native(&img, &B::default())
        .expect("gaussian apply");
    let got = voxels(&out);
    for (i, (&a, &b)) in got.iter().zip(data.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "zero sigma must not change voxel {i}: expected {b}, got {a}"
        );
    }
}

/// Spatial metadata (origin, spacing, direction) is preserved.
#[test]
fn gaussian_preserves_metadata() {
    let filter = GaussianFilter::<()>::new(vec![GaussianSigma::new_unchecked(0.5)]);
    let sp = Spacing::new([2.0, 3.0, 4.0]);
    let img = Image::from_flat_on(
        vec![1.0_f32; 2 * 2 * 2],
        [2, 2, 2],
        Point::new([10.0, 20.0, 30.0]),
        sp,
        Direction::identity(),
        &B::default(),
    )
    .expect("valid test image");
    let out = filter
        .apply_native(&img, &B::default())
        .expect("gaussian apply");
    assert_eq!(out.spacing(), img.spacing(), "spacing must be preserved");
    assert_eq!(out.origin(), img.origin(), "origin must be preserved");
}

/// Output shape must equal input shape after smoothing (padding=kernel_size/2).
#[test]
fn gaussian_preserves_shape() {
    let filter = GaussianFilter::<()>::new(vec![GaussianSigma::new_unchecked(1.5)]);
    let img = make_image(vec![1.0_f32; 5 * 6 * 7], [5, 6, 7]);
    let out = filter
        .apply_native(&img, &B::default())
        .expect("gaussian apply");
    assert_eq!(
        out.shape(),
        img.shape(),
        "shape must be preserved after Gaussian"
    );
}

// ── gaussian_smooth_normalized_flat_3d (ritk#1467) ────────────────────────

/// Normalised convolution keeps a constant field constant up to every face,
/// where the zero-padded smoother darkens it, and matches the zero-padded
/// smoother wherever the kernel fits inside the volume.
#[test]
fn normalized_smoothing_preserves_constants_at_the_border() {
    use ritk_filter::gaussian::{gaussian_smooth_flat_3d, gaussian_smooth_normalized_flat_3d};
    let dims = [12usize, 13, 14];
    let n = dims.iter().product::<usize>();
    let sigma = [GaussianSigma::new_unchecked(1.5); 3];
    let spacing = [1.0, 1.0, 1.0];

    let constant = vec![1000.0f32; n];
    let normalized = gaussian_smooth_normalized_flat_3d(&constant, dims, sigma, spacing);
    let zero_padded = gaussian_smooth_flat_3d(&constant, dims, sigma, spacing);
    let max_err = normalized
        .iter()
        .map(|&v| (v - 1000.0).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "normalised constant drifts by {max_err}");
    assert!(
        zero_padded[0] < 700.0,
        "precondition: zero padding darkens the corner"
    );

    let ramp: Vec<f32> = (0..n).map(|i| (i % 97) as f32).collect();
    let a = gaussian_smooth_normalized_flat_3d(&ramp, dims, sigma, spacing);
    let b = gaussian_smooth_flat_3d(&ramp, dims, sigma, spacing);
    let r = 5; // ⌈3σ⌉ for σ = 1.5
    let at = |z: usize, y: usize, x: usize| (z * dims[1] + y) * dims[2] + x;
    for z in r..dims[0] - r {
        for y in r..dims[1] - r {
            for x in r..dims[2] - r {
                let i = at(z, y, x);
                assert!(
                    (a[i] - b[i]).abs() < 1e-3,
                    "interior {i}: {} vs {}",
                    a[i],
                    b[i]
                );
            }
        }
    }
}

/// At a border voxel the output is the Gaussian-weighted mean of the in-bounds
/// voxels only: for a 1-voxel-thick line the brute-force weighted mean
/// `Σ_{in} w_k I_k / Σ_{in} w_k` is the reference.
#[test]
fn normalized_smoothing_is_the_in_bounds_weighted_mean() {
    use ritk_filter::gaussian::gaussian_smooth_normalized_flat_3d;
    let line: Vec<f32> = (0..9).map(|i| (i * i) as f32).collect();
    let dims = [1usize, 1, 9];
    let sigma = [GaussianSigma::new_unchecked(1.0); 3];
    let out = gaussian_smooth_normalized_flat_3d(&line, dims, sigma, [1.0; 3]);
    let kernel = ritk_filter::gaussian_kernel(1.0f32, Some(3));
    for (p, &got) in out.iter().enumerate() {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (k, &w) in kernel.iter().enumerate() {
            let s = p as isize + k as isize - 3;
            if (0..9).contains(&s) {
                num += f64::from(w) * f64::from(line[s as usize]);
                den += f64::from(w);
            }
        }
        let want = num / den;
        assert!(
            (f64::from(got) - want).abs() < 1e-4,
            "p={p}: {got} vs {want}"
        );
    }
}
