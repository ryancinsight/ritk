use super::*;
use ritk_io::{
    ContourGeometricType, RtContour, RtDoseGrid, RtDoseSummationType, RtDoseType, RtRoiInfo,
    RtRoiInterpretedType, RtStructureSet,
};

fn square_roi() -> RtStructureSet {
    RtStructureSet {
        structure_set_label: "RT".to_owned(),
        structure_set_name: None,
        rois: vec![RtRoiInfo {
            roi_number: 1,
            roi_name: "PTV".to_owned(),
            roi_description: None,
            roi_interpreted_type: Some(RtRoiInterpretedType::from_dicom_str("PTV")),
            display_color: Some([255, 0, 0]),
            contours: vec![RtContour {
                geometric_type: ContourGeometricType::ClosedPlanar,
                points: vec![
                    [0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 2.0, 2.0],
                    [0.0, 0.0, 2.0],
                ],
            }],
        }],
    }
}

fn uniform_dose_3x3() -> RtDoseGrid {
    RtDoseGrid {
        rows: 3,
        cols: 3,
        n_frames: 1,
        dose_type: RtDoseType::Physical,
        dose_summation_type: RtDoseSummationType::Plan,
        dose_grid_scaling: 1.0,
        frame_offsets: vec![0.0],
        dose_gy: vec![2.0; 9],
        image_position: Some([0.0, 0.0, 0.0]),
        image_orientation: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        pixel_spacing: Some([1.0, 1.0]),
        referenced_rt_plan_sop_instance_uid: None,
    }
}

#[test]
fn point_in_polygon_square() {
    let poly = vec![[0.0, 0.0], [0.0, 3.0], [3.0, 3.0], [3.0, 0.0]];
    assert!(point_in_polygon(1.5, 1.5, &poly));
    assert!(!point_in_polygon(4.0, 4.0, &poly));
}

#[test]
fn compute_roi_dvh_uniform_dose_is_step_like() {
    let analytics = compute_roi_dose_analytics(
        &square_roi(),
        &uniform_dose_3x3(),
        1,
        VolumeGeometry {
            shape: [1, 3, 3],
            origin: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            spacing: [1.0, 1.0, 1.0],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    )
    .expect("analytics");

    assert!(analytics.voxel_count > 0);
    assert!((analytics.mean_dose_gy - 2.0).abs() < 1e-6);
    assert!((analytics.max_dose_gy - 2.0).abs() < 1e-6);
    assert!((analytics.min_dose_gy - 2.0).abs() < 1e-6);
    assert_eq!(
        analytics.curve.first().map(|p| p.volume_fraction_ge),
        Some(1.0)
    );
    assert_eq!(
        analytics.curve.last().map(|p| p.volume_fraction_ge),
        Some(1.0)
    );
}

#[test]
fn compute_roi_dvh_missing_roi_returns_none() {
    let result = compute_roi_dose_analytics(
        &square_roi(),
        &uniform_dose_3x3(),
        99,
        VolumeGeometry {
            shape: [1, 3, 3],
            origin: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            spacing: [1.0, 1.0, 1.0],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    );
    assert!(result.is_none());
}

#[test]
fn select_nth_smallest_returns_expected_rank_value() {
    let mut data = vec![9.0_f32, 1.0, 5.0, 7.0, 3.0];
    let value = select_nth_smallest(&mut data, 1).expect("rank value");
    assert_eq!(value, 3.0);
}

#[test]
fn build_dvh_curve_histogram_monotonic_volume_fraction() {
    let samples = vec![1.0_f32, 2.0, 2.0, 4.0];
    let curve = build_dvh_curve_histogram(&samples, 4.0, 4);
    assert_eq!(curve.len(), 5);
    for pair in curve.windows(2) {
        assert!(pair[0].volume_fraction_ge >= pair[1].volume_fraction_ge);
    }
    assert_eq!(curve[0].volume_fraction_ge, 1.0);
}

/// Regression for #1324: the ROI mean dose must not drift once the running
/// sum exceeds 2^24. 3M samples alternating 70.0 / 70.5 Gy sum to ~2.1e8,
/// where a sequential f32 fold rounds each add to a 16 Gy ulp; the exact
/// mean is 70.25 Gy.
#[test]
fn summarize_dose_samples_mean_is_exact_for_large_roi() {
    let mut samples: Vec<f32> = (0..3_000_000)
        .map(|i| if i % 2 == 0 { 70.0 } else { 70.5 })
        .collect();
    let summary = summarize_dose_samples(&mut samples).expect("non-empty ROI");
    assert_eq!(summary.mean_dose, 70.25);
    assert_eq!(summary.min_dose, 70.0);
    assert_eq!(summary.max_dose, 70.5);
    assert_eq!(summary.d95, 70.0);
}

/// D95 rank uses integer arithmetic: floor((n - 1) / 20).
#[test]
fn summarize_dose_samples_d95_rank() {
    let mut samples: Vec<f32> = (0..41).rev().map(|v| v as f32).collect();
    let summary = summarize_dose_samples(&mut samples).expect("non-empty ROI");
    assert_eq!(summary.d95, 2.0);
    assert_eq!(summary.mean_dose, 20.0);
}

/// The DVH rasteriser tests voxel centres in the continuous-index frame of
/// `patient_to_voxel` (#1225): a contour on the voxel edges around centres
/// 2..=4 selects exactly those 3×3 voxels, not a mask shifted by one voxel.
///
/// Analytical: dose(r, c) = r + c on a 6×6 grid; the 3×3 block centred on
/// (3, 3) has mean 6 Gy, min 4, max 8. The pre-fix (r + ½) test selected
/// rows/cols 1..=3: mean 4 Gy. Axial CT tensor-order direction (depth→z,
/// row→y, col→x).
#[test]
fn compute_roi_dvh_mask_follows_contour_voxel_centres() {
    let mut rt_struct = square_roi();
    rt_struct.rois[0].contours[0].points = vec![
        [1.5, 1.5, 0.0],
        [4.5, 1.5, 0.0],
        [4.5, 4.5, 0.0],
        [1.5, 4.5, 0.0],
    ];
    let mut dose = uniform_dose_3x3();
    dose.rows = 6;
    dose.cols = 6;
    dose.dose_gy = (0..36).map(|i| f64::from(i / 6 + i % 6)).collect();
    let analytics = compute_roi_dose_analytics(
        &rt_struct,
        &dose,
        1,
        VolumeGeometry {
            shape: [1, 6, 6],
            origin: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            spacing: [1.0, 1.0, 1.0],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    )
    .expect("analytics");
    assert_eq!(analytics.voxel_count, 9);
    assert_eq!(analytics.mean_dose_gy, 6.0);
    assert_eq!(analytics.min_dose_gy, 4.0);
    assert_eq!(analytics.max_dose_gy, 8.0);
}
