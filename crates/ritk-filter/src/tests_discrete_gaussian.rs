use super::*;
use crate::edge::GaussianSigma;
use coeus_core::SequentialBackend;
use ritk_core::image::Image;
use ritk_image::test_support as ts;
use ritk_image::Image as NativeImage;
use ritk_spatial::{Direction, Point, Spacing};
type B = coeus_core::SequentialBackend;

fn make_image(vals: Vec<f32>, shape: [usize; 3]) -> Image<f32, B, 3> {
    ts::make_image::<f32, B, 3>(vals, shape)
}
fn make_image_with_spacing(
    vals: Vec<f32>,
    shape: [usize; 3],
    spacing: [f64; 3],
) -> Image<f32, B, 3> {
    ts::make_image_with_spacing::<f32, B, 3>(vals, shape, spacing)
}
fn vals(img: &Image<f32, B, 3>) -> Vec<f32> {
    img.data().to_vec().expect("test tensor is valid")
}

// Helper: near-zero sigma that lies below the 1e-9 skip threshold.
// sigma = 1e-100 → variance ≈ 0 → pixel_sigma << 1e-9 → no kernel built (identity).
const NEAR_ZERO_SIGMA: f64 = 1e-100;

#[test]
fn test_uniform_image_is_unchanged_by_gaussian() {
    let img = make_image(vec![7.0_f32; 125], [5, 5, 5]);
    let out = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(1.0)]).apply(&img);
    for &x in &vals(&out) {
        assert!((x - 7.0).abs() < 1e-4);
    }
}

#[test]
fn test_output_shape_matches_input() {
    let img = make_image(vec![1.0_f32; 216], [6, 6, 6]);
    let out = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(2.0)]).apply(&img);
    assert_eq!(out.shape(), img.shape());
}

#[test]
fn test_larger_variance_produces_more_smoothing_on_step_edge() {
    let mut v: Vec<f32> = vec![0.0; 8];
    v.extend(vec![100.0; 8]);
    let img = make_image(v, [1, 1, 16]);
    let sv = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(0.5),
            GaussianSigma::new_unchecked(0.5),
            GaussianSigma::new_unchecked(0.5),
        ])
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    let lv = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(0.5),
            GaussianSigma::new_unchecked(0.5),
            GaussianSigma::new_unchecked(4.0),
        ])
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    assert!((50.0 - lv[8]).abs() < (50.0 - sv[8]).abs());
}

#[test]
fn test_use_image_spacing_accounts_for_spacing() {
    let mut v: Vec<f32> = vec![0.0; 8];
    v.extend(vec![100.0; 8]);
    let img_a = make_image_with_spacing(v.clone(), [1, 1, 16], [1.0, 1.0, 1.0]);
    let img_b = make_image_with_spacing(v.clone(), [1, 1, 16], [1.0, 1.0, 2.0]);
    let f = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(4.0)]);
    let a8 = vals(&f.apply(&img_a))[8];
    let b8 = vals(&f.apply(&img_b))[8];
    assert!((100.0 - a8).abs() > (100.0 - b8).abs());
}

#[test]
fn test_zero_variance_produces_identity() {
    let v: Vec<f32> = (0..27).map(|i| i as f32).collect();
    let img = make_image(v.clone(), [3, 3, 3]);
    // zero variance = sigma = 0 → use new_isotropic(0.0) which accepts variance directly
    let out = DiscreteGaussianFilter::<B>::new_isotropic(0.0)
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img);
    for (&e, &a) in v.iter().zip(vals(&out).iter()) {
        assert!((e - a).abs() < 1e-4);
    }
}

#[test]
fn test_spatial_metadata_preserved() {
    let t = Tensor::<f32, B>::from_slice([3, 3, 3], &[1.0_f32; 27]).expect("test tensor is valid");
    let origin = Point::new([1.0, 2.0, 3.0]);
    let spacing = Spacing::new([0.5, 1.0, 2.0]);
    let dir = Direction::identity();
    let img = Image::new(t, origin, spacing, dir)
        .expect("invariant: fixture tensor has the declared rank");
    let out = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(1.0)]).apply(&img);
    assert_eq!(out.origin(), &origin);
    assert_eq!(out.spacing(), &spacing);
    assert_eq!(out.direction(), &dir);
}

#[test]
fn native_discrete_gaussian_preserves_geometry_and_matches_kernel() {
    let dimensions = [2, 3, 4];
    let values: Vec<f32> = (0..24).map(|index| index as f32 * 0.25).collect();
    let origin = Point::new([2.0, 3.0, 5.0]);
    let spacing = Spacing::new([0.5, 1.0, 2.0]);
    let direction = Direction::identity();
    let image = NativeImage::from_flat_on(
        values.clone(),
        dimensions,
        origin,
        spacing,
        direction,
        &SequentialBackend,
    )
    .expect("invariant: valid native image");
    let filter = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(1.0)])
        .with_spacing_mode(SpacingMode::Physical);

    let output = filter
        .apply_native(&image)
        .expect("native discrete Gaussian succeeds");

    assert_eq!(output.shape(), dimensions);
    assert_eq!(*output.origin(), origin);
    assert_eq!(*output.spacing(), spacing);
    assert_eq!(*output.direction(), direction);
    assert_eq!(
        output.data_slice().expect("contiguous output"),
        discrete_gaussian_smooth_flat(
            values,
            dimensions,
            &spacing,
            &filter.variance,
            filter.maximum_error,
            filter.spacing_mode,
        )
    );
}

#[test]
fn test_maximum_error_smaller_produces_larger_kernel() {
    let mut v: Vec<f32> = vec![0.0; 8];
    v.extend(vec![100.0; 8]);
    let img = make_image(v, [1, 1, 16]);
    // sigma=2.0 → variance=4.0 (same as original var=4.0); near-zero sigmas for unused dims
    let loose = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(2.0),
        ])
        .with_maximum_error(0.1)
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    let strict = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(2.0),
        ])
        .with_maximum_error(0.001)
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    assert!((50.0 - strict[8]).abs() <= (50.0 - loose[8]).abs() + 1.0);
}

#[test]
fn test_per_dimension_variance_applied_independently() {
    let mut v = vec![0.0_f32; 64];
    v[4 * 8 + 4] = 100.0;
    let img = make_image(v, [1, 8, 8]);
    // sigma=2.0 in dim2 (x) only; near-zero sigma in dim1 (y) → no y-smoothing
    let ov = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(2.0),
        ])
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    assert!(ov[4 * 8 + 3] > 1.0);
    assert!(ov[4 * 8 + 5] > 1.0);
    assert!(ov[3 * 8 + 4] < 1.0);
    assert!(ov[5 * 8 + 4] < 1.0);
}

#[test]
fn test_impulse_response_matches_discrete_gaussian() {
    // The impulse response of the separable filter IS its kernel. ITK's discrete
    // Gaussian kernel is g[d] = e^{-t}·I_|d|(t), t = pixel variance (Lindeberg's
    // discrete analog of the Gaussian) — NOT a sampled continuous Gaussian. The
    // untruncated form sums to 1 exactly (Σ_n I_n(t) = e^t); the filter truncates
    // at maximum_error = 0.01 and renormalises, so each tap exceeds the untruncated
    // value by the redistributed tail mass (< 1.2 %).
    let n = 31usize;
    let c = 15usize;
    let t = 4.0f64; // pixel variance (Voxel mode, sigma = 2 ⇒ t = sigma² = 4)
    let sigma = t.sqrt();
    let mut imp = vec![0.0_f32; n];
    imp[c] = 1.0;
    let img = make_image(imp, [1, 1, n]);
    let ov = vals(
        &DiscreteGaussianFilter::<B>::new(vec![
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(NEAR_ZERO_SIGMA),
            GaussianSigma::new_unchecked(sigma),
        ])
        .with_spacing_mode(SpacingMode::Voxel)
        .apply(&img),
    );
    // Independent scipy.special.ive(arange(6), 4.0) reference.
    // Radius five is the first support retaining at least 99% mass.
    let coeff: [f64; 6] = [
        0.20700192122398664,
        0.1787508395024353,
        0.11762650147276903,
        0.061124338029666284,
        0.025939994428269594,
        0.009244349173127098,
    ];
    let s = coeff[0] + 2.0 * coeff[1..].iter().sum::<f64>();
    let radius = coeff.len() - 1;

    let mut total = 0.0f64;
    for (k, &ovk) in ov.iter().enumerate().take(n) {
        let d = (k as i64 - c as i64).unsigned_abs() as usize;
        let expected = if d <= radius { coeff[d] / s } else { 0.0 };
        total += ovk as f64;
        assert!(
            (ovk as f64 - expected).abs() < 1e-6,
            "tap {k}: filter {} vs ITK discrete Gaussian {expected}",
            ovk
        );
    }
    assert!(
        (total - 1.0).abs() < 1e-5,
        "impulse response must sum to 1: {total}"
    );
}

#[test]
#[should_panic]
fn test_empty_variance_panics() {
    let _ = DiscreteGaussianFilter::<B>::new(vec![]);
}
#[test]
#[should_panic]
fn test_maximum_error_zero_panics() {
    let _ = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(1.0)])
        .with_maximum_error(0.0);
}
#[test]
#[should_panic]
fn test_maximum_error_one_panics() {
    let _ = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(1.0)])
        .with_maximum_error(1.0);
}

#[test]
fn wide_discrete_gaussian_matches_scaled_reference() {
    // Independent scipy.special.ive values before and after truncation.
    for (t, radius, raw, center) in [
        (400.0, 52, 0.01995335628193999, 0.02012816934164747),
        (720.0, 69, 0.01487028418550917, 0.015014510281528863),
        (900.0, 77, 0.013299924124068156, 0.013431473866732825),
    ] {
        assert!((bessel::scaled_orders(t, 257)[0] - raw).abs() < 1e-15);
        let k = gaussian_operator_1d(t, 0.01, 257, 0);
        assert_eq!(k.len(), 2 * radius + 1);
        assert!((f64::from(k[radius]) - center).abs() < 1e-9);
    }
    for t in [0.0, 709.8, 745.2, 4096.0, 4096.1, 1e8, f64::MAX] {
        let k = gaussian_operator_1d(t, 0.01, 257, 0);
        assert!(k.iter().eq(k.iter().rev()));
        assert!(k.iter().all(|&x| x.is_finite() && x >= 0.0));
        assert!((k.iter().copied().map(f64::from).sum::<f64>() - 1.0).abs() < 1e-7);
    }
}

#[test]
fn wide_physical_gaussian_preserves_short_constant_volume() {
    let image = make_image_with_spacing(vec![7.0; 125], [5; 3], [0.5, 0.75, 1.0]);
    let flat = discrete_gaussian_smooth_flat(
        vec![7.0; 125],
        [5; 3],
        image.spacing(),
        &[225.0],
        0.01,
        SpacingMode::Physical,
    );
    assert!(flat.iter().all(|&x| (x - 7.0).abs() < 1e-4));
    let filter = DiscreteGaussianFilter::<B>::new(vec![GaussianSigma::new_unchecked(15.0)]);
    assert!(vals(&filter.apply(&image))
        .iter()
        .all(|&x| (x - 7.0).abs() < 1e-4));
}

#[test]
fn support_follows_mass_beyond_128() {
    // scipy.special.ive, renormalized at the first 99% crossing.
    for (t, radius, center, edge) in [
        (2500.0, 129, 0.008056594814644382, 0.0002889111194010044),
        (4096.0, 165, 0.006294807657354892, 0.00022682070608429376),
        (10000.0, 258, 0.004028707107594982, 0.00014446236044011695),
        (1e6, 2576, 0.0004029641660001904, 1.459909901729494e-5),
    ] {
        let k = gaussian_operator_1d(t, 0.01, 64, 0);
        assert_eq!(k.len(), 2 * radius + 1);
        assert!((f64::from(k[radius]) - center).abs() < 5e-10);
        assert!((f64::from(k[0]) - edge).abs() < 2e-11);
    }
}

#[test]
fn wide_volume_matches_direct_replicate_with_signed_taps() {
    let dims = [3, 7, 41];
    let src: Vec<f32> = (0..861).map(|i| (i % 13) as f32 / 13.0).collect();
    let signed: Vec<f32> = (0..65).map(|i| (i % 9) as f32 * 0.01 - 0.04).collect();
    for (dim, stride) in [287, 41, 1].into_iter().enumerate() {
        let len = dims[dim];
        for kernel in [signed.clone(), gaussian_operator_1d(10000.0, 0.01, len, 0)] {
            let mut axes = [None, None, None];
            axes[dim] = Some(kernel.clone());
            let actual = convolve_separable(src.clone(), dims, &axes);
            for (i, &value) in actual.iter().enumerate() {
                let pos = i / stride % len;
                let mut expected = 0.0;
                for (j, &weight) in kernel.iter().enumerate() {
                    let offset = (pos + j).saturating_sub(kernel.len() / 2).min(len - 1);
                    let index = i - pos * stride + offset * stride;
                    expected += f64::from(src[index]) * f64::from(weight);
                }
                assert!((f64::from(value) - expected).abs() < 2e-6);
            }
        }
    }
}

#[test]
fn extreme_smoothing_preserves_replicated_edge_mass() {
    let k = gaussian_operator_1d(f64::MAX, 0.01, 5, 0);
    let out = convolve_separable(
        vec![2.0, 0.0, 1.0, 0.0, 6.0],
        [1, 1, 5],
        &[None, None, Some(k)],
    );
    assert!(out.iter().all(|&x| (x - 4.0).abs() < 1e-6));
}
