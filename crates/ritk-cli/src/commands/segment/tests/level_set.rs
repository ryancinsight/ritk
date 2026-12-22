#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
use super::*;

// ── Helper: signed-distance function for a sphere ────────────────────────────

fn make_phi_sphere(dims: [usize; 3], center: [f64; 3], radius: f64) -> Image<f32, Backend, 3> {
    let backend = Backend::default();
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    let mut data = vec![0.0_f32; n];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let dist = ((iz as f64 - center[0]).powi(2)
                    + (iy as f64 - center[1]).powi(2)
                    + (ix as f64 - center[2]).powi(2))
                .sqrt();
                data[iz * ny * nx + iy * nx + ix] = (dist - radius) as f32;
            }
        }
    }
    let tensor = Tensor::<f32, Backend>::from_slice_on(dims, &data, &backend)
        .expect("test fixture tensor build failed");
    Image::new(
        tensor,
        Point::new([0.0; 3]),
        Spacing::new([1.0; 3]),
        Direction::identity(),
    )
    .expect("invariant: fixture tensor has the declared rank")
}

// -- Shape-detection tests --------------------------------------------------

#[test]
fn test_segment_shape_detection_creates_output_with_correct_shape() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    let image = make_sphere_image();
    let phi = make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0);
    ritk_io::write_nifti(&input, &image).unwrap();
    ritk_io::write_nifti(&phi_path, &phi).unwrap();
    let mut args = default_args(input.clone(), output.clone(), SegmentMethod::ShapeDetection);
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    assert!(output.exists(), "output file must exist");
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    assert_eq!(mask.shape(), [5, 5, 5], "shape must be preserved");
}

#[test]
fn test_segment_shape_detection_output_is_binary() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    let image = make_sphere_image();
    let phi = make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0);
    ritk_io::write_nifti(&input, &image).unwrap();
    ritk_io::write_nifti(&phi_path, &phi).unwrap();
    let mut args = default_args(input.clone(), output.clone(), SegmentMethod::ShapeDetection);
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    {
        let vals = mask
            .data_slice()
            .expect("invariant: image storage is contiguous");
        for &v in vals {
            assert!(v == 0.0 || v == 1.0, "output must be binary, got {v}");
        }
    }
}

#[test]
fn test_segment_shape_detection_missing_phi_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    let args = default_args(input.clone(), output.clone(), SegmentMethod::ShapeDetection);
    let msg = run(args).unwrap_err().to_string();
    assert!(
        msg.contains("--initial-phi"),
        "error must mention --initial-phi, got: {msg}"
    );
}

// -- Threshold-level-set tests -----------------------------------------------

#[test]
fn test_segment_threshold_level_set_creates_output_with_correct_shape() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    let image = make_sphere_image();
    let phi = make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0);
    ritk_io::write_nifti(&input, &image).unwrap();
    ritk_io::write_nifti(&phi_path, &phi).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.lower_threshold = Some(5.0);
    args.upper_threshold = Some(250.0);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    assert!(output.exists(), "output file must exist");
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    assert_eq!(mask.shape(), [5, 5, 5], "shape must be preserved");
}

#[test]
fn test_segment_threshold_level_set_output_is_binary() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    let image = make_sphere_image();
    let phi = make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0);
    ritk_io::write_nifti(&input, &image).unwrap();
    ritk_io::write_nifti(&phi_path, &phi).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.lower_threshold = Some(5.0);
    args.upper_threshold = Some(250.0);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    {
        let vals = mask
            .data_slice()
            .expect("invariant: image storage is contiguous");
        for &v in vals {
            assert!(v == 0.0 || v == 1.0, "output must be binary, got {v}");
        }
    }
}

#[test]
fn test_segment_threshold_level_set_missing_phi_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.lower_threshold = Some(5.0);
    args.upper_threshold = Some(250.0);
    assert!(run(args).unwrap_err().to_string().contains("--initial-phi"));
}

#[test]
fn test_segment_threshold_level_set_missing_lower_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0)).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.upper_threshold = Some(250.0);
    assert!(run(args)
        .unwrap_err()
        .to_string()
        .contains("--lower-threshold"));
}

#[test]
fn test_segment_threshold_level_set_missing_upper_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0)).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.lower_threshold = Some(5.0);
    assert!(run(args)
        .unwrap_err()
        .to_string()
        .contains("--upper-threshold"));
}

#[test]
fn test_segment_threshold_level_set_lower_gt_upper_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0)).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::ThresholdLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.lower_threshold = Some(250.0);
    args.upper_threshold = Some(5.0);
    let msg = run(args).unwrap_err().to_string();
    assert!(
        msg.contains("must be") && msg.contains("<="),
        "error must explain bound constraint, got: {msg}"
    );
}

// -- Chan-Vese tests -------------------------------------------------------

#[test]
fn test_segment_chan_vese_creates_output_with_correct_shape() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");

    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();

    let mut args = default_args(input.clone(), output.clone(), SegmentMethod::ChanVese);
    args.level_set_max_iterations = 10;

    run(args).expect("chan-vese should succeed");

    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    assert_eq!(mask.shape(), [5, 5, 5], "output shape must match input");
}

#[test]
fn test_segment_chan_vese_output_is_binary() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    let mut args = default_args(input.clone(), output.clone(), SegmentMethod::ChanVese);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    {
        let slice = mask
            .data_slice()
            .expect("invariant: image storage is contiguous");
        for (i, &v) in slice.iter().enumerate() {
            assert!(
                v == 0.0 || v == 1.0,
                "output voxel {} must be binary, got {}",
                i,
                v
            );
        }
    }
}

// -- Geodesic active contour tests -----------------------------------------

#[test]
fn test_segment_geodesic_active_contour_creates_output_with_correct_shape() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");

    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.5)).unwrap();

    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::GeodesicActiveContour,
    );
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 10;

    run(args).expect("geodesic-active-contour should succeed");

    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    assert_eq!(mask.shape(), [5, 5, 5], "output shape must match input");
}

#[test]
fn test_segment_geodesic_active_contour_output_is_binary() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.5)).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::GeodesicActiveContour,
    );
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    {
        let slice = mask
            .data_slice()
            .expect("invariant: image storage is contiguous");
        for (i, &v) in slice.iter().enumerate() {
            assert!(
                v == 0.0 || v == 1.0,
                "output voxel {} must be binary, got {}",
                i,
                v
            );
        }
    }
}

#[test]
fn test_segment_geodesic_active_contour_missing_phi_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");

    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();

    let args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::GeodesicActiveContour,
    );
    let msg = run(args).unwrap_err().to_string();
    assert!(
        msg.contains("--initial-phi"),
        "error must mention --initial-phi, got: {msg}"
    );
}

// -- Laplacian level set tests -----------------------------------------------

#[test]
fn test_segment_laplacian_level_set_creates_output_with_correct_shape() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");

    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.5)).unwrap();

    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::LaplacianLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 10;

    run(args).expect("laplacian-level-set should succeed");

    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    assert_eq!(mask.shape(), [5, 5, 5], "output shape must match input");
}

#[test]
fn test_segment_laplacian_level_set_output_is_binary() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    let output = dir.path().join("mask.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    ritk_io::write_nifti(&phi_path, &make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.5)).unwrap();
    let mut args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::LaplacianLevelSet,
    );
    args.initial_phi = Some(phi_path);
    args.level_set_max_iterations = 50;
    run(args).unwrap();
    let mask = ritk_io::read_nifti::<Backend, _>(&output, &Default::default()).unwrap();
    {
        let slice = mask
            .data_slice()
            .expect("invariant: image storage is contiguous");
        for (i, &v) in slice.iter().enumerate() {
            assert!(
                v == 0.0 || v == 1.0,
                "output voxel {} must be binary, got {}",
                i,
                v
            );
        }
    }
}

#[test]
fn test_segment_laplacian_level_set_missing_phi_returns_error() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let output = dir.path().join("mask.nii");

    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();

    let args = default_args(
        input.clone(),
        output.clone(),
        SegmentMethod::LaplacianLevelSet,
    );
    let msg = run(args).unwrap_err().to_string();
    assert!(
        msg.contains("--initial-phi"),
        "error must mention --initial-phi, got: {msg}"
    );
}

// -- Pre-smoothing sigma validation (#1531) ---------------------------------

/// A zero, negative or NaN `--sigma` used to reach `GaussianSigma::new_unchecked`.
/// In a release build the level-set smoother then returned its input, so the
/// command "succeeded" with no smoothing. It must be rejected before running.
#[test]
fn test_segment_level_sets_reject_non_positive_sigma() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("image.nii");
    let phi_path = dir.path().join("phi.nii");
    ritk_io::write_nifti(&input, &make_sphere_image()).unwrap();
    let phi = make_phi_sphere([5, 5, 5], [2.0, 2.0, 2.0], 1.0);
    ritk_io::write_nifti(&phi_path, &phi).unwrap();
    for method in [
        SegmentMethod::ShapeDetection,
        SegmentMethod::LaplacianLevelSet,
        SegmentMethod::GeodesicActiveContour,
    ] {
        for sigma in [0.0_f32, -2.0, f32::NAN] {
            let output = dir.path().join("mask.nii");
            let mut args = default_args(input.clone(), output.clone(), method.clone());
            args.initial_phi = Some(phi_path.clone());
            args.sigma = sigma;
            let msg = run(args).unwrap_err().to_string();
            assert!(msg.contains("--sigma"), "{method:?} σ={sigma}: {msg}");
            assert!(
                !output.exists(),
                "{method:?} σ={sigma} must not write output"
            );
        }
    }
}
