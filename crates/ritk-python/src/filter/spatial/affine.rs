use crate::errors::{RitkPyError, RitkResult};
use crate::image::{into_py_image, Backend, PyImage};
use coeus_core::FloatElement;
use pyo3::prelude::*;
use ritk_filter::ResampleImageFilter;
use ritk_image::tensor::Tensor;
use ritk_interpolation::LinearInterpolator;
use ritk_interpolation::{BSplineInterpolator, Lanczos5Interpolator, NearestNeighborInterpolator};
use ritk_transform::affine::affine::AffineTransform;
use ritk_transform::affine::translation::TranslationTransform;
use std::sync::Arc;

/// Rotate a 3-D image about its geometric centre.
///
/// The result matches SimpleITK's
/// `Euler3DTransform.SetRotation(angle_x, angle_y, angle_z)` (with its default
/// `ComputeZYX = false`, i.e. `R = R_z·R_x·R_y`) about the image centre, for
/// arbitrary single- or multi-axis rotations, spacings, and origins. Each
/// `angle_<axis>` rotates about the corresponding physical axis.
///
/// The output grid is identical to the input grid (same shape, spacing, and
/// origin).  Out-of-bounds voxels receive `default_pixel_value`.
///
/// Args:
///     image:               Input PyImage.
///     angle_x:             Rotation about physical X axis in radians (default 0.0).
///     angle_y:             Rotation about physical Y axis in radians (default 0.0).
///     angle_z:             Rotation about physical Z axis in radians (default 0.0).
///     mode:                Interpolation mode — "linear" (default), "nearest",
///                          "bspline", "lanczos".
///     default_pixel_value: Fill value for voxels outside the field of view
///                          (default 0.0).
///
/// Returns:
///     Rotated PyImage with identical shape, spacing, origin, and direction.
///
/// Raises:
///     ValueError: if `mode` is not one of the recognised modes.
#[pyfunction]
#[pyo3(signature = (image, angle_x=0.0_f64, angle_y=0.0_f64, angle_z=0.0_f64, mode="linear", default_pixel_value=0.0_f64))]
pub fn rotate_image(
    py: Python<'_>,
    image: &PyImage,
    angle_x: f64,
    angle_y: f64,
    angle_z: f64,
    mode: &str,
    default_pixel_value: f64,
) -> RitkResult<PyImage> {
    let mode = mode.to_string();
    let inner = Arc::clone(&image.inner);
    py.detach(move || -> Result<_, String> {
        let shape = inner.shape();
        let device = Backend::default();

        // The native image stores tensor axes as [Z, Y, X], while physical
        // points are [X, Y, Z]. Let the image direction map the tensor
        // midpoint instead of manually reversing the axes here.
        let centre_point = inner.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([
            (f64::from_count(shape[0]) - 1.0) / 2.0,
            (f64::from_count(shape[1]) - 1.0) / 2.0,
            (f64::from_count(shape[2]) - 1.0) / 2.0,
        ]));
        let centre: Vec<f32> = centre_point
            .as_slice()
            .iter()
            .map(|value| *value as f32)
            .collect();
        let centre_t = Tensor::<f32, Backend>::from_slice_on([3], &centre, &device)
            .map_err(|e| e.to_string())?;
        // Zero translation (pure rotation about centre).
        let translation = Tensor::<f32, Backend>::zeros_on([3], &device).map_err(|e| e.to_string())?;
        // Build the rotation to match SimpleITK's `Euler3DTransform`
        // (`ComputeZYX = false`, the default), whose physical-space matrix is
        // `M = R_z(angle_z) · R_x(angle_x) · R_y(angle_y)`. Resample consumes
        // physical points in [X, Y, Z] order, so pass M without permutation.
        // Using the explicit matrix instead of `RigidTransform`'s
        // `R_z·R_y·R_x` Euler builder preserves SimpleITK's composition for
        // simultaneous multi-axis rotations, not just one axis at a time.
        let m = euler_zxy_matrix(angle_x, angle_y, angle_z);
        let a: Vec<f32> = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| m[i][j] as f32)
            .collect();
        let matrix = Tensor::<f32, Backend>::from_slice_on([3, 3], &a, &device)
            .map_err(|e| e.to_string())?;
        let transform = AffineTransform::<Backend, 3>::new(matrix, translation, centre_t);

        match mode.as_str() {
            "nearest" => Ok(ResampleImageFilter::new_from_reference(inner.as_ref(), transform.clone(), NearestNeighborInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "linear" => Ok(ResampleImageFilter::new_from_reference(inner.as_ref(), transform.clone(), LinearInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "bspline" => Ok(ResampleImageFilter::new_from_reference(inner.as_ref(), transform.clone(), BSplineInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "lanczos" => Ok(ResampleImageFilter::new_from_reference(inner.as_ref(), transform, Lanczos5Interpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            other => Err(format!(
                "rotate_image: unknown interpolation mode '{}'. Use: nearest, linear, bspline, lanczos",
                other
            )) }
    })
    .map_err(RitkPyError::value)
    .map(into_py_image)
}

/// Translate (shift) a 3-D image by a physical offset.
///
/// Implements `scipy.ndimage.shift` / SimpleITK TranslationTransform parity.
/// The output grid is identical to the input grid (same shape, spacing, origin,
/// and direction).  Out-of-bounds voxels receive `default_pixel_value`.
///
/// Args:
///     image:               Input PyImage.
///     shift_z:             Translation along Z axis in physical units (mm, default 0.0).
///     shift_y:             Translation along Y axis in physical units (mm, default 0.0).
///     shift_x:             Translation along X axis in physical units (mm, default 0.0).
///     mode:                Interpolation mode — "linear" (default), "nearest",
///                          "bspline", "lanczos".
///     default_pixel_value: Fill value for voxels outside the field of view
///                          (default 0.0).
///
/// Returns:
///     Shifted PyImage with identical shape, spacing, origin, and direction.
///
/// Raises:
///     ValueError: if `mode` is not one of the recognised modes.
#[pyfunction]
#[pyo3(signature = (image, shift_z=0.0_f64, shift_y=0.0_f64, shift_x=0.0_f64, mode="linear", default_pixel_value=0.0_f64))]
pub fn shift_image(
    py: Python<'_>,
    image: &PyImage,
    shift_z: f64,
    shift_y: f64,
    shift_x: f64,
    mode: &str,
    default_pixel_value: f64,
) -> RitkResult<PyImage> {
    let mode = mode.to_string();
    let inner = Arc::clone(&image.inner);
    py.detach(move || -> Result<_, String> {
        let device = Backend::default();

        // TranslationTransform shifts the OUTPUT→INPUT mapping, so we negate.
        // Its vector is in physical [X, Y, Z] order, while the Python API is
        // intentionally named in NumPy [Z, Y, X] order.
        let translation = Tensor::<f32, Backend>::from_slice_on(
            [3],
            &[
                f32::from_f64(-shift_x),
                f32::from_f64(-shift_y),
                f32::from_f64(-shift_z),
            ],
            &device,
        )
        .map_err(|e| e.to_string())?;
        let transform = TranslationTransform::<Backend, 3>::new(translation);

        match mode.as_str() {
            "nearest" => Ok(ResampleImageFilter::new_from_reference(
                inner.as_ref(),
                transform.clone(),
                NearestNeighborInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "linear" => Ok(ResampleImageFilter::new_from_reference(
                inner.as_ref(),
                transform.clone(),
                LinearInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "bspline" => Ok(ResampleImageFilter::new_from_reference(
                inner.as_ref(),
                transform.clone(),
                BSplineInterpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            "lanczos" => Ok(ResampleImageFilter::new_from_reference(
                inner.as_ref(),
                transform,
                Lanczos5Interpolator::new(),
            )
            .with_default_pixel_value(default_pixel_value)
            .apply(inner.as_ref())),
            other => Err(format!(
                "shift_image: unknown mode '{}'. Use: nearest, linear, bspline, lanczos",
                other
            )),
        }
    })
    .map_err(RitkPyError::value)
    .map(into_py_image)
}

/// 3×3 product of two row-major matrices.
fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for (i, ci) in c.iter_mut().enumerate() {
        for (j, cij) in ci.iter_mut().enumerate() {
            *cij = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

/// Rotation matrix `R_z(angle_z) · R_x(angle_x) · R_y(angle_y)` in physical
/// [x, y, z] coordinates — the composition SimpleITK's `Euler3DTransform` uses
/// with its default `ComputeZYX = false`.
fn euler_zxy_matrix(angle_x: f64, angle_y: f64, angle_z: f64) -> [[f64; 3]; 3] {
    let (sa, ca) = angle_x.sin_cos();
    let (sb, cb) = angle_y.sin_cos();
    let (sg, cg) = angle_z.sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
    let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
    let rz = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
    matmul3(rz, matmul3(rx, ry))
}

/// Sample an affine transform onto a reference grid as a dense displacement
/// field, matching `SimpleITK.TransformToDisplacementField` for an
/// `AffineTransform`.
///
/// Returns the field `D(p) = T(p) − p`, `T(p) = M·(p − c) + c + t`, as three
/// scalar component images `(disp_z, disp_y, disp_x)` on the reference grid —
/// the order `filter.warp` consumes. `matrix` is row-major 3×3, `translation`
/// and `center` are length-3, all in the physical `(x, y, z)` frame (SimpleITK's
/// `AffineTransform` convention).
///
/// The reference should carry its loaded geometry (e.g. via `ritk.io.read_image`)
/// so its Direction matches the file; physical points are taken from the
/// canonical index→world transform.
#[pyfunction]
#[pyo3(signature = (reference, matrix, translation, center=[0.0, 0.0, 0.0]))]
pub fn transform_to_displacement_field(
    py: Python<'_>,
    reference: &PyImage,
    matrix: [[f64; 3]; 3],
    translation: [f64; 3],
    center: [f64; 3],
) -> RitkResult<(PyImage, PyImage, PyImage)> {
    let arc = Arc::clone(&reference.inner);
    let (dz, dy, dx) = py.detach(|| {
        ritk_filter::transform_to_displacement_field(arc.as_ref(), matrix, translation, center)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })?;
    Ok((into_py_image(dz), into_py_image(dy), into_py_image(dx)))
}

/// Apply an affine transform to an image's geometry (origin + direction),
/// leaving the voxel data and spacing unchanged. Matches
/// `SimpleITK.TransformGeometry` for an `AffineTransform`.
///
/// ITK applies the inverse linear map: `origin' = A⁻¹·(origin − c − t) + c`,
/// `direction' = A⁻¹·direction`. `matrix` is row-major 3×3, `translation` and
/// `center` are length-3, all in the physical `(x, y, z)` frame.
///
/// The image should carry its loaded geometry (e.g. via `ritk.io.read_image`) so
/// its Direction matches the file.
#[pyfunction]
#[pyo3(signature = (image, matrix, translation, center=[0.0, 0.0, 0.0]))]
pub fn transform_geometry(
    py: Python<'_>,
    image: &PyImage,
    matrix: [[f64; 3]; 3],
    translation: [f64; 3],
    center: [f64; 3],
) -> RitkResult<PyImage> {
    let arc = Arc::clone(&image.inner);
    py.detach(|| {
        ritk_filter::transform_geometry(arc.as_ref(), matrix, translation, center)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    use ritk_core::spatial::Point;
    use ritk_spatial::{CoordinateMap, CurvilinearArray, Direction, Spacing};
    #[test]
    fn beam_grid_identity_and_subsample_shifts_sample_the_fan() {
        let map = CoordinateMap::CurvilinearArray(
            CurvilinearArray::centred(
                ritk_spatial::length_millimetres(0.0005),
                ritk_spatial::length_millimetres(0.06),
                ritk_spatial::angle_radians(0.02),
                5,
            )
            .expect("fan"),
        );
        let src = crate::image::ScalarImage::from_flat_on(
            (0u8..80).map(f32::from).collect(),
            [2, 5, 8],
            Point::origin(),
            Spacing::uniform(0.0005),
            Direction::identity(),
            &Backend::default(),
        )
        .expect("fixture")
        .with_coordinate_map(map)
        .expect("fan");
        let image = into_py_image(src);
        Python::initialize();
        let out = Python::attach(|py| shift_image(py, &image, 0.0, 0.0, 0.0, "nearest", -1.0))
            .expect("identity");
        assert_eq!(out.inner.coordinate_map(), image.inner.coordinate_map());
        assert_eq!(
            crate::image::image_to_vec(&out.inner),
            crate::image::image_to_vec(&image.inner)
        );

        // A 0.625 mm axial shift on the centre beam moves the source by
        // exactly 1.25 radial samples. Off-axis, invert the shifted fan
        // independently. The input ramp makes trilinear values analytic.
        let shifted =
            Python::attach(|py| shift_image(py, &image, 0.0, 0.000625, 0.0, "linear", -1.0))
                .expect("axial shift");
        assert_eq!(shifted.inner.coordinate_map(), image.inner.coordinate_map());
        let (values, shape) = crate::image::image_to_vec(&shifted.inner);
        assert_eq!(shape, [2, 5, 8]);
        for (i, &v) in values.iter().enumerate() {
            let z = f64::from(u8::try_from(i / 40).expect("slice"));
            let b = f64::from(u8::try_from((i / 8) % 5).expect("beam"));
            let s = f64::from(u8::try_from(i % 8).expect("sample"));
            let angle = (b - 2.0) * 0.02;
            let radius = 60.0 + 0.5 * s;
            let lateral = radius * angle.sin();
            let axial = radius * angle.cos() - 0.625;
            let source_sample = (lateral.hypot(axial) - 60.0) / 0.5;
            let source_beam = (lateral.atan2(axial) / 0.02 + 2.0).clamp(0.0, 4.0);
            let expected = if source_sample < -0.5 {
                -1.0
            } else {
                40.0 * z + 8.0 * source_beam + source_sample.max(0.0)
            };
            assert!(
                (f64::from(v) - expected).abs() < 5e-5,
                "voxel {i}: {v} vs {expected}"
            );
        }
    }
}
