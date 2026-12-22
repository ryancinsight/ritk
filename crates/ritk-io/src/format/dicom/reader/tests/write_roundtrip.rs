#![expect(unused_imports, reason = "ratchet RITK-LINT-1")]
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use arrayvec::ArrayString;

use super::super::detection::is_likely_dicom_file;
use super::super::geometry::{
    analyze_slice_spacing, dot, normalize, resample_frames_linear, slice_normal_from_iop,
};
use super::super::loader::{
    load_dicom_series_with_metadata, load_from_series, read_dicom_series_with_metadata,
};
use super::super::pixel::{decode_pixel_bytes, read_slice_pixels};
use super::super::scan::scan_dicom_directory;
use super::super::types::{
    DicomReadMetadata, DicomSeriesInfo, DicomSliceMetadata, PatientPosition,
};
use super::support::*;
use crate::format::dicom::{
    DicomObjectNode, DicomPreservationSet, DicomPreservedElement, DicomTag, DicomValue,
};
use ritk_core::image::Image;
use ritk_dicom::TransferSyntaxKind;
use ritk_spatial::{Direction, Point, Spacing};
#[test]
fn test_write_series_load_series_intensity_roundtrip() {
    use ritk_core::image::Image;
    use ritk_image::tensor::Tensor;
    use ritk_spatial::{Direction, Point, Spacing};
    type B = coeus_core::SequentialBackend;

    let tmp = tempfile::tempdir().expect("tempdir");
    let series_path = tmp.path().join("e2e_roundtrip_series");

    // 4 slices × 4 rows × 4 cols = 64 voxels.
    // Intensities 0..=63, row-major order.
    let (depth, rows, cols) = (4usize, 4usize, 4usize);
    let original_data: Vec<f32> = (0..(depth * rows * cols)).map(|i| i as f32).collect();
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on([depth, rows, cols], &original_data, &device)
        .expect("test tensor is valid");
    let image = Image::<f32, B, 3>::new(
        tensor,
        Point::new([0.0, 0.0, 0.0]),
        Spacing::new([1.0, 1.0, 1.0]),
        // Canonical RITK axis-aligned orientation for `[depth, row, col] =
        // [z, y, x]`. `Direction::identity()` is a transposed orientation whose
        // DICOM normal is `-depth`, so a normal-sorting reader would return the
        // volume with the depth index reversed.
        Direction::from_row_major([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
    )
    .expect("invariant: fixture tensor has the declared rank");

    crate::format::dicom::writer::write_dicom_series(&series_path, &image)
        .expect("write_dicom_series must succeed");

    let loaded_image = load_dicom_series_with_metadata::<B, _>(&series_path, &device)
        .expect("load_dicom_series_with_metadata must succeed")
        .0;

    let loaded_vals = loaded_image
        .data_slice()
        .expect("invariant: decoded image storage is contiguous");
    assert_eq!(
        loaded_vals.len(),
        original_data.len(),
        "loaded voxel count must equal original"
    );
    // Analytical bound per slice: slope = range / 65535 = 15 / 65535 ≈ 2.29e-4.
    // DS format {:.6} stores the slope/intercept with at most 0.5e-6 rounding error
    // per coefficient. Accumulated slope error over max u16 (65535):
    // 65535 * 0.5e-6 ≈ 0.033.
    // Quantization from round(): slope / 2 ≈ 1.14e-4.
    // Total analytical bound: 65535 * 0.5e-6 + 0.5e-6 + slope / 2.
    let slice_range = 15.0f32;
    let slope = slice_range / 65535.0_f32;
    let ds_half_ulp = 0.5e-6_f32;
    let tol = 65535.0_f32 * ds_half_ulp + ds_half_ulp + slope / 2.0_f32;
    // The writer writes per-slice rescale; reader applies per-slice rescale.
    // Re-sort loaded voxels by z-position. The series may be loaded in sorted order.
    for (idx, (&orig, &loaded)) in original_data.iter().zip(loaded_vals.iter()).enumerate() {
        let err = (loaded - orig).abs();
        assert!(
            err <= tol,
            "voxel[{idx}]: |{loaded} - {orig}| = {err} > tol {tol}; slope={slope}"
        );
    }
}

#[test]
fn native_dicom_loader_matches_legacy_loader() {
    use coeus_core::SequentialBackend;
    use ritk_image::tensor::{Shape, Tensor};
    type B = coeus_core::SequentialBackend;

    let tmp = tempfile::tempdir().expect("tempdir");
    let series_path = tmp.path().join("native_dicom_parity");

    let (depth, rows, cols) = (3usize, 4usize, 5usize);
    let original_data: Vec<f32> = (0..(depth * rows * cols))
        .map(|i| (i as f32 * 0.5) - 7.0)
        .collect();
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on([depth, rows, cols], &original_data, &device)
        .expect("test tensor is valid");
    let image = Image::<f32, B, 3>::new(
        tensor,
        Point::new([3.0, -2.0, 11.0]),
        Spacing::new([1.25, 0.8, 0.6]),
        Direction::from_row_major([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
    )
    .expect("invariant: fixture tensor has the declared rank");

    crate::format::dicom::writer::write_dicom_series(&series_path, &image)
        .expect("write_dicom_series must succeed");

    let (legacy, legacy_meta) =
        load_dicom_series_with_metadata::<B, _>(&series_path, &device).expect("legacy load");
    let (native, native_meta) =
        load_dicom_series_with_metadata(&series_path, &SequentialBackend).expect("native load");

    assert_eq!(native.shape(), legacy.shape());
    let legacy_values = legacy.data_slice().expect("legacy data must be contiguous");
    assert_eq!(
        native.data_slice().expect("native data must be contiguous"),
        legacy_values,
        "native DICOM loader must reuse the same decoded voxel contract"
    );

    assert_eq!(native_meta.dimensions, legacy_meta.dimensions);
    assert_eq!(native_meta.spacing, legacy_meta.spacing);
    assert_eq!(native_meta.origin, legacy_meta.origin);
    assert_eq!(native_meta.direction, legacy_meta.direction);
    assert_eq!(native.spacing().to_array(), legacy.spacing().to_array());
    assert_eq!(native.origin().to_array(), legacy.origin().to_array());
    for row in 0..3 {
        for col in 0..3 {
            assert_eq!(
                native.direction()[(row, col)],
                legacy.direction()[(row, col)],
                "direction[{row},{col}]"
            );
        }
    }
}

#[test]
fn test_write_metadata_series_load_series_intensity_roundtrip() {
    use ritk_core::image::Image;
    use ritk_image::tensor::{Shape, Tensor};
    use ritk_spatial::{Direction, Point, Spacing};
    use std::collections::HashMap;
    type B = coeus_core::SequentialBackend;

    let tmp = tempfile::tempdir().expect("tempdir");
    let series_path = tmp.path().join("e2e_meta_roundtrip");

    let (depth, rows, cols) = (3usize, 4usize, 4usize);
    // Each slice: values starting at z*16, range = 15.
    let original_data: Vec<f32> = (0..(depth * rows * cols))
        .map(|i| {
            let slice_idx = i / (rows * cols);
            let intra_idx = i % (rows * cols);
            (slice_idx * 16 + intra_idx) as f32
        })
        .collect();
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on([depth, rows, cols], &original_data, &device)
        .expect("test tensor is valid");
    let image = Image::<f32, B, 3>::new(
        tensor,
        Point::new([5.0, 10.0, -20.0]),
        Spacing::new([1.5, 0.5, 0.5]),
        Direction::identity(),
    )
    .expect("invariant: fixture tensor has the declared rank");

    let meta = DicomReadMetadata {
        series_instance_uid: Some("1.2.3.4.5.6.999".try_into().unwrap()),
        study_instance_uid: Some("1.2.3.4.5.6.998".try_into().unwrap()),
        frame_of_reference_uid: None,
        series_description: None,
        modality: Some(ArrayString::from("CT").unwrap()),
        patient_id: Some("E2E001".to_string()),
        patient_name: Some("E2E^Patient".to_string()),
        study_date: Some(ArrayString::from("20250101").unwrap()),
        series_date: None,
        series_time: None,
        dimensions: [rows, cols, depth],
        spacing: [1.5, 0.5, 0.5].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        origin: [5.0, 10.0, -20.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        // RITK axial: NÌ‚=[0,0,1], F_c=[0,1,0], F_r=[1,0,0]
        direction: [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        bits_allocated: Some(16),
        bits_stored: Some(16),
        high_bit: Some(15),
        photometric_interpretation: Some(ArrayString::from("MONOCHROME2").unwrap()),
        slices: Vec::new(),
        private_tags: HashMap::new(),
        preservation: crate::format::dicom::DicomPreservationSet::new(),
        patient_weight_kg: None,
        enhanced_pet_suv: None,
        slice_sources: None,
        classic_mr_group: None,
        enhanced_pet_selection: None,
        classic_pet_calibration: None,
        pet_pixels_in_bq_per_ml: false,
        decay_correction: None,
        radionuclide_total_dose_bq: None,
        radiopharmaceutical_start_time: None,
        radionuclide_half_life_s: None,
    };

    crate::format::dicom::writer::write_dicom_series_with_metadata(
        &series_path,
        &image,
        Some(&meta),
    )
    .expect("write_dicom_series_with_metadata must succeed");

    let (loaded_image, loaded_meta) =
        load_dicom_series_with_metadata::<B, _>(&series_path, &device)
            .expect("load_dicom_series_with_metadata must succeed");

    // --- Intensity round-trip ---
    let loaded_vals = loaded_image
        .data_slice()
        .expect("invariant: decoded image storage is contiguous");
    assert_eq!(
        loaded_vals.len(),
        original_data.len(),
        "voxel count must match"
    );
    // Analytical slope per slice: each slice has range=15, slope = 15/65535.
    // DS format {:.6} stores the slope/intercept with at most 0.5e-6 rounding error
    // per coefficient. Accumulated slope error over max u16 (65535):
    // 65535 * 0.5e-6 ≈ 0.033.
    // Quantization from round(): slope / 2 ≈ 1.14e-4.
    // Total analytical bound: 65535 * 0.5e-6 + 0.5e-6 + slope / 2.
    let slice_range = 15.0f32;
    let slope = slice_range / 65535.0_f32;
    let ds_half_ulp = 0.5e-6_f32;
    let tol = 65535.0_f32 * ds_half_ulp + ds_half_ulp + slope / 2.0_f32;
    for (idx, (&orig, &loaded)) in original_data.iter().zip(loaded_vals.iter()).enumerate() {
        let err = (loaded - orig).abs();
        assert!(
            err <= tol,
            "voxel[{idx}]: |{loaded} - {orig}| = {err} > tol {tol}"
        );
    }

    // --- Spatial metadata round-trip ---
    let pos_tol = 1e-4_f64;
    assert!(
        (loaded_meta.origin_mm()[0] - 5.0).abs() < pos_tol,
        "origin[0] must be 5.0; got {}",
        loaded_meta.origin_mm()[0]
    );
    assert!(
        (loaded_meta.origin_mm()[1] - 10.0).abs() < pos_tol,
        "origin[1] must be 10.0; got {}",
        loaded_meta.origin_mm()[1]
    );
    assert!(
        (loaded_meta.origin_mm()[2] - (-20.0_f64)).abs() < pos_tol,
        "origin[2] must be -20.0; got {}",
        loaded_meta.origin_mm()[2]
    );
    assert!(
        (loaded_meta.spacing_mm()[0] - 1.5).abs() < pos_tol,
        "spacing[0] (Δz) must be 1.5; got {}",
        loaded_meta.spacing_mm()[0]
    );
    assert!(
        (loaded_meta.spacing_mm()[1] - 0.5).abs() < pos_tol,
        "spacing[1] (ΔRow) must be 0.5; got {}",
        loaded_meta.spacing_mm()[1]
    );
    assert!(
        (loaded_meta.spacing_mm()[2] - 0.5).abs() < pos_tol,
        "spacing[2] (ΔCol) must be 0.5; got {}",
        loaded_meta.spacing_mm()[2]
    );
}
