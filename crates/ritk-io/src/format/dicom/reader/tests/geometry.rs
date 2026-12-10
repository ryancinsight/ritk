#![expect(unused_imports, reason = "ratchet RITK-LINT-1")]
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::super::detection::is_likely_dicom_file;
use super::super::geometry::{
    analyze_slice_spacing, dot, normalize, resample_frames_linear, resampled_frame_count,
    slice_normal_from_iop, SliceCoverage, SpacingUniformity,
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
use arrayvec::ArrayString;
use ritk_core::image::Image;
use ritk_dicom::TransferSyntaxKind;
use ritk_image::tensor::{Shape, Tensor};
use ritk_spatial::{Direction, Point, Spacing};
#[test]
fn test_analyze_slice_spacing_uniform() {
    // 5 slices at 0, 1, 2, 3, 4 mm
    let positions = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
    let report = analyze_slice_spacing(&positions);
    assert!(
        (report.nominal_spacing - 1.0).abs() < 1e-10,
        "nominal_spacing={}",
        report.nominal_spacing
    );
    assert!(
        report.max_relative_deviation < 1e-10,
        "max_relative_deviation={}",
        report.max_relative_deviation
    );
    assert_eq!(report.spacing_uniformity, SpacingUniformity::Uniform);
    assert_eq!(report.slice_coverage, SliceCoverage::Complete);
    assert!(report.missing_between.is_empty());
}

#[test]
fn test_analyze_slice_spacing_nonuniform() {
    // Positions: 0, 1, 2.2, 3.2, 4.2 — gap[1] = 1.2, others = 1.0, median = 1.0
    let positions = vec![0.0_f64, 1.0, 2.2, 3.2, 4.2];
    let report = analyze_slice_spacing(&positions);
    // nominal = median([1.0, 1.2, 1.0, 1.0]) = 1.0
    assert!(
        (report.nominal_spacing - 1.0).abs() < 1e-10,
        "nominal_spacing={}",
        report.nominal_spacing
    );
    // max relative deviation = |1.2 - 1.0| / 1.0 = 0.2 (20%)
    assert!(
        (report.max_relative_deviation - 0.2).abs() < 1e-10,
        "max_relative_deviation={}",
        report.max_relative_deviation
    );
    assert_eq!(report.spacing_uniformity, SpacingUniformity::Nonuniform);
    // gap[1]=1.2 < 1.5 × 1.0: no missing slices
    assert_eq!(report.slice_coverage, SliceCoverage::Complete);
}

#[test]
fn test_analyze_slice_spacing_missing_slice() {
    // 4 slices at 0, 1, 3, 4 mm — gap[1] = 2.0, nominal = 1.0
    let positions = vec![0.0_f64, 1.0, 3.0, 4.0];
    let report = analyze_slice_spacing(&positions);
    // gaps: [1.0, 2.0, 1.0]; median = 1.0
    assert!(
        (report.nominal_spacing - 1.0).abs() < 1e-10,
        "nominal_spacing={}",
        report.nominal_spacing
    );
    assert_eq!(report.slice_coverage, SliceCoverage::HasMissingSlices);
    // gap[1] = 2.0 > 1.5 × 1.0
    assert_eq!(report.missing_between, vec![1_usize]);
    // max relative deviation = 1.0 (100%) — also nonuniform
    assert_eq!(report.spacing_uniformity, SpacingUniformity::Nonuniform);
}

#[test]
fn test_resample_frames_linear_identity_on_uniform() {
    // 4 frames, 2×2 pixels each, uniform spacing 1.0 mm, flat row-major storage.
    let frame_len = 4;
    let frames: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, // frame 0
        5.0, 6.0, 7.0, 8.0, // frame 1
        9.0, 10.0, 11.0, 12.0, // frame 2
        13.0, 14.0, 15.0, 16.0, // frame 3
    ];
    let positions = vec![0.0_f64, 1.0, 2.0, 3.0];
    let resampled = resample_frames_linear(&frames, frame_len, &positions, 1.0);
    assert_eq!(resampled.len(), 4 * frame_len, "flat element count");
    for (i, (&o, &g)) in frames.iter().zip(resampled.iter()).enumerate() {
        assert!(
            (o - g).abs() < 1e-5,
            "element[{}]: expected {}, got {}",
            i,
            o,
            g
        );
    }
}

#[test]
fn test_resample_frames_linear_missing_slice() {
    // All-constant frames: src[0]=10, src[1]=20, src[2]=40, src[3]=50 (per-pixel)
    let frame_len = 4; // 2×2 pixels
    let mut frames = Vec::new();
    for v in [10.0_f32, 20.0, 40.0, 50.0] {
        frames.extend(std::iter::repeat_n(v, frame_len));
    }
    let positions = vec![0.0_f64, 1.0, 3.0, 4.0];
    let resampled = resample_frames_linear(&frames, frame_len, &positions, 1.0);
    // N_target = round((4.0 - 0.0) / 1.0) + 1 = 5
    assert_eq!(resampled.len(), 5 * frame_len, "expected 5 output frames");
    fn frame(resampled: &[f32], k: usize, frame_len: usize) -> &[f32] {
        &resampled[k * frame_len..(k + 1) * frame_len]
    }
    // Frame 0 (pos=0.0) → src[0] = 10.0
    for &v in frame(&resampled, 0, frame_len) {
        assert!((v - 10.0).abs() < 1e-5, "frame[0] pixel={}", v);
    }
    // Frame 1 (pos=1.0) → exactly src[1] = 20.0
    for &v in frame(&resampled, 1, frame_len) {
        assert!((v - 20.0).abs() < 1e-5, "frame[1] pixel={}", v);
    }
    // Frame 2 (pos=2.0) → midpoint of src[1](pos=1.0) and src[2](pos=3.0)
    // t = (2.0 - 1.0) / (3.0 - 1.0) = 0.5 → 0.5×20 + 0.5×40 = 30.0
    for &v in frame(&resampled, 2, frame_len) {
        assert!((v - 30.0).abs() < 1e-4, "frame[2] pixel={}", v);
    }
    // Frame 3 (pos=3.0) → exactly src[2] = 40.0
    for &v in frame(&resampled, 3, frame_len) {
        assert!((v - 40.0).abs() < 1e-5, "frame[3] pixel={}", v);
    }
    // Frame 4 (pos=4.0) → src[3] = 50.0
    for &v in frame(&resampled, 4, frame_len) {
        assert!((v - 50.0).abs() < 1e-5, "frame[4] pixel={}", v);
    }
}

#[test]
fn test_resample_frames_linear_nonuniform_interpolation() {
    let frame_len = 1;
    // src values: 0, 10, 20, 30, 40
    let frames: Vec<f32> = vec![0.0, 10.0, 20.0, 30.0, 40.0];
    let positions = vec![0.0_f64, 1.0, 2.1, 3.1, 4.1];
    let resampled = resample_frames_linear(&frames, frame_len, &positions, 1.0);
    assert_eq!(resampled.len(), 5, "5 target frames");
    // Frame 0 → exact src[0] = 0.0 (t=0, clamp)
    assert!(
        (resampled[0] - 0.0).abs() < 1e-5,
        "frame[0]={}",
        resampled[0]
    );
    // Frame 1 → exact src[1] = 10.0 (exact match at pos=1.0)
    assert!(
        (resampled[1] - 10.0).abs() < 1e-5,
        "frame[1]={}",
        resampled[1]
    );
    // Frame 2 → interpolated between src[1](10.0) and src[2](20.0)
    let t = (2.0_f64 - 1.0) / (2.1 - 1.0);
    let expected = (1.0 - t) as f32 * 10.0 + t as f32 * 20.0;
    assert!(
        (resampled[2] - expected).abs() < 1e-4,
        "frame[2]: expected {:.5}, got {:.5}",
        expected,
        resampled[2]
    );
}

#[test]
fn test_resample_frames_linear_multirow_matches_scalar_per_row() {
    // ATLAS-ARCH-008: flat multi-pixel-per-frame resampling must equal the
    // scalar (frame_len=1) result applied independently to each pixel lane --
    // the row-major flattening must not couple lanes.
    let positions = vec![0.0_f64, 1.0, 2.6, 3.6];
    let lane0: Vec<f32> = vec![0.0, 10.0, 20.0, 30.0];
    let lane1: Vec<f32> = vec![100.0, 90.0, 80.0, 70.0];
    let mut flat = Vec::with_capacity(lane0.len() * 2);
    for (&a, &b) in lane0.iter().zip(lane1.iter()) {
        flat.push(a);
        flat.push(b);
    }
    let resampled = resample_frames_linear(&flat, 2, &positions, 1.0);
    let expected_lane0 = resample_frames_linear(&lane0, 1, &positions, 1.0);
    let expected_lane1 = resample_frames_linear(&lane1, 1, &positions, 1.0);
    assert_eq!(resampled.len(), expected_lane0.len() * 2);
    for (k, (&e0, &e1)) in expected_lane0.iter().zip(expected_lane1.iter()).enumerate() {
        assert_eq!(resampled[k * 2], e0, "lane 0 at frame {k}");
        assert_eq!(resampled[k * 2 + 1], e1, "lane 1 at frame {k}");
    }
}

#[test]
fn test_resampled_frame_count_matches_grid_and_handles_invalid_spacing() {
    let positions = [0.0_f64, 1.0, 3.0, 4.0];
    assert_eq!(resampled_frame_count(&positions, 1.0), 5);
    assert_eq!(resampled_frame_count(&positions, 0.0), positions.len());
    assert_eq!(resampled_frame_count(&positions, f64::NAN), positions.len());
    assert_eq!(resampled_frame_count(&[], 1.0), 0);
}

#[test]
fn test_normalize_unit_vector() {
    let v = normalize([3.0, 0.0, 0.0]).expect("non-zero");
    assert!((v[0] - 1.0).abs() < 1e-10 && v[1].abs() < 1e-10 && v[2].abs() < 1e-10);
    // Diagonal unit vector
    let d = normalize([1.0, 1.0, 1.0]).expect("non-zero");
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    assert!((len - 1.0).abs() < 1e-10, "len={}", len);
    // Zero vector → None
    assert!(normalize([0.0, 0.0, 0.0]).is_none());
}

#[test]
fn test_slice_normal_from_iop_axial() {
    let iop = [1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0];
    let n = slice_normal_from_iop(iop).expect("valid iop");
    assert!(
        (n[0]).abs() < 1e-10 && (n[1]).abs() < 1e-10 && (n[2] - 1.0).abs() < 1e-10,
        "normal={:?}",
        n
    );
}

#[test]
fn test_dot_product() {
    assert!((dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) - 32.0).abs() < 1e-10);
    assert!((dot([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])).abs() < 1e-10);
}

#[test]
fn test_load_from_series_oblique_direction_uses_column_slice_convention() {
    use ritk_core::image::Image;
    use ritk_spatial::{Direction, Point, Spacing};
    use std::collections::HashMap;
    type B = coeus_core::SequentialBackend;

    let temp = tempfile::tempdir().unwrap();
    let series_path = temp.path().join("coronal_series");

    let (depth, rows, cols) = (3usize, 2usize, 2usize);
    let data = vec![500.0f32; depth * rows * cols];
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on([depth, rows, cols], &(data), &device)
        .expect("test tensor is valid");
    let image = Image::<f32, B, 3>::new(
        tensor,
        Point::new([0.0, 0.0, 0.0]),
        Spacing::new([1.5, 1.0, 1.0]),
        Direction::identity(),
    )
    .expect("invariant: fixture tensor has the declared rank");

    // Coronal IOP: F_r=[1,0,0], F_c=[0,0,-1], NÌ‚=F_r×F_c=[0,1,0].
    // RITK direction = from_column_slice([NÌ‚, F_c, F_r]) = [0,1,0, 0,0,-1, 1,0,0].
    let meta = DicomReadMetadata {
        series_instance_uid: Some("2.25.61001".try_into().unwrap()),
        study_instance_uid: Some("2.25.61002".try_into().unwrap()),
        frame_of_reference_uid: None,
        series_description: None,
        modality: Some(ArrayString::from("CT").unwrap()),
        patient_id: None,
        patient_name: None,
        study_date: None,
        series_date: None,
        series_time: None,
        dimensions: [rows, cols, depth],
        spacing: [1.5, 1.0, 1.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        origin: [0.0, 0.0, 0.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        direction: [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        bits_allocated: Some(16),
        bits_stored: Some(16),
        high_bit: Some(15),
        photometric_interpretation: Some(ArrayString::from("MONOCHROME2").unwrap()),
        slices: Vec::new(),
        private_tags: HashMap::new(),
        preservation: crate::format::dicom::DicomPreservationSet::new(),
        patient_weight_kg: None,
        enhanced_pet_suv: None,
        classic_plane_sources: None,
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
    .expect("write_dicom_series_with_metadata must not fail");

    let (loaded_image, _) = load_dicom_series_with_metadata::<B, _>(&series_path, &device)
        .expect("load_dicom_series_with_metadata must not fail");

    // RITK convention: from_column_slice([NÌ‚, F_c, F_r]) = from_column_slice([0,1,0, 0,0,-1, 1,0,0]):
    //   col0=[0,1,0]: direction[(0,0)]=0, direction[(1,0)]=1, direction[(2,0)]=0
    //   col1=[0,0,-1]: direction[(0,1)]=0, direction[(1,1)]=0, direction[(2,1)]=-1
    //   col2=[1,0,0]:  direction[(0,2)]=1, direction[(1,2)]=0, direction[(2,2)]=0
    let dir = loaded_image.direction().0;
    const TOL: f64 = 1e-5;

    // Column 0 = slice normal NÌ‚ = [0, 1, 0]
    assert!(
        dir[(0, 0)].abs() < TOL,
        "dir[(0,0)] must be 0.0; got {}",
        dir[(0, 0)]
    );
    assert!(
        (dir[(1, 0)] - 1.0).abs() < TOL,
        "dir[(1,0)] must be 1.0; got {}",
        dir[(1, 0)]
    );
    assert!(
        dir[(2, 0)].abs() < TOL,
        "dir[(2,0)] must be 0.0; got {}",
        dir[(2, 0)]
    );

    // Column 1 = col cosines F_c = [0, 0, -1]
    assert!(
        dir[(0, 1)].abs() < TOL,
        "dir[(0,1)] must be 0.0; got {}",
        dir[(0, 1)]
    );
    assert!(
        dir[(1, 1)].abs() < TOL,
        "dir[(1,1)] must be 0.0; got {}",
        dir[(1, 1)]
    );
    // Discriminating: from_column_slice → -1.0; from_row_slice (wrong) → +1.0
    assert!(
        (dir[(2, 1)] + 1.0).abs() < TOL,
        "dir[(2,1)] must be -1.0 (column-slice convention); \
         from_row_slice would give +1.0; got {}",
        dir[(2, 1)]
    );

    // Column 2 = row cosines F_r = [1, 0, 0]
    assert!(
        (dir[(0, 2)] - 1.0).abs() < TOL,
        "dir[(0,2)] must be 1.0; got {}",
        dir[(0, 2)]
    );
    // Discriminating: from_column_slice → 0.0 here; old convention had 1.0 at (1,2)
    assert!(
        dir[(1, 2)].abs() < TOL,
        "dir[(1,2)] must be 0.0 (RITK column-slice convention); got {}",
        dir[(1, 2)]
    );
    assert!(
        dir[(2, 2)].abs() < TOL,
        "dir[(2,2)] must be 0.0; got {}",
        dir[(2, 2)]
    );
}

#[test]
fn resampling_distinguishes_interpolated_planes_from_copied_edges() {
    use super::super::geometry::resample_frames_with_provenance;
    use crate::SliceProvenance::{Acquired, Copied, Interpolated};

    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let (frames, positions, mut provenance) = tracing::info_span!("arrange")
        .in_scope(|| ([2.0, 5.0, 9.0], [0.0, 0.75, 1.75], Vec::new()));
    let data = tracing::info_span!("act").in_scope(|| {
        resample_frames_with_provenance(&frames, 1, &positions, 1.0, |source| {
            provenance.push(source);
        })
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(data, [2.0, 6.0, 9.0]);
    assert_eq!(provenance, [Acquired, Interpolated, Copied]);
}

#[test]
fn classic_repeated_acquisition_planes_are_rejected_before_decode() {
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    use super::super::geometry::validate_distinct_slice_positions;
    for (positions, repeats, spacing) in [(20, 2, 5.0), (40, 5, 3.0)] {
        let slices: Vec<_> = (0..positions)
            .flat_map(|z| {
                (0..repeats).map(move |_| DicomSliceMetadata {
                    image_position_patient: Some([0.0, 0.0, f64::from(z) * spacing]
                        .map(Length::from_unit::<Millimeter>)),
                    image_orientation_patient: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
                    ..Default::default()
                })
            })
            .collect();
        assert!(validate_distinct_slice_positions(&slices).is_err());
        let single_stack: Vec<_> = slices.into_iter().step_by(repeats as usize).collect();
        assert!(validate_distinct_slice_positions(&single_stack).is_ok());
    }
}

#[test]
fn missing_classic_planes_have_independent_linear_values_and_provenance() {
    use super::super::geometry::{resample_frames_with_provenance, SliceProvenance};
    let mut provenance = Vec::new();
    let values = resample_frames_with_provenance(
        &[0.0, 10.0, 40.0, 50.0, 60.0],
        1,
        &[0.0, 5.0, 20.0, 25.0, 30.0],
        5.0,
        |source| provenance.push(source),
    );
    use SliceProvenance::{Acquired, Interpolated};
    assert_eq!(provenance, [Acquired, Acquired, Interpolated, Interpolated, Acquired, Acquired, Acquired]);
    for (actual, expected) in values.iter().zip([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]) {
        assert!((actual - expected).abs() < 1e-5);
    }
}

#[test]
fn classic_plane_source_indices_track_the_actual_interpolation() {
    use super::super::geometry::resample_frames_with_sources;
    use super::super::types::ClassicPlaneSource::{Acquired, Copied, Interpolated};
    let mut sources = Vec::new();
    let values = resample_frames_with_sources(&[2.0, 8.0], 1, &[0.0, 1.5], 1.0, |source| sources.push(source));
    assert_eq!(sources, [Acquired(0), Interpolated { lower: 0, upper: 1, fraction: 2.0 / 3.0 }, Copied(1)]);
    assert!((values[1] - 6.0).abs() < 1e-5);
}
