use super::*;
use aequitas::systems::si::units::Millimeter;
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
fn compute_roi_dvh_uniform_dose_is_step_like() {
    let analytics = compute_roi_dose_analytics(
        &square_roi(),
        &uniform_dose_3x3(),
        1,
        VolumeGeometry {
            shape: [1, 3, 3],
            origin: [Length::from_unit::<Millimeter>(0.); 3],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            spacing: [Length::from_unit::<Millimeter>(1.); 3],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    )
    .expect("analytics");

    assert!(analytics.voxel_count > 0);
    assert!((analytics.mean_dose.into_base() - 2.0).abs() < 1e-6);
    assert!((analytics.max_dose.into_base() - 2.0).abs() < 1e-6);
    assert!((analytics.min_dose.into_base() - 2.0).abs() < 1e-6);
    assert_eq!(
        analytics
            .curve
            .first()
            .map(|p| p.volume_fraction_ge.into_base()),
        Some(1.0)
    );
    assert_eq!(
        analytics
            .curve
            .last()
            .map(|p| p.volume_fraction_ge.into_base()),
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
            origin: [Length::from_unit::<Millimeter>(0.); 3],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            spacing: [Length::from_unit::<Millimeter>(1.); 3],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    );
    assert!(result.is_none());
}

#[test]
fn large_mixed_roi_preserves_mean() {
    let samples = (0..3_000_000)
        .map(|i| AbsorbedDose::from_base(if i % 2 == 0 { 70. } else { 70.5 }))
        .collect();
    let dvh = Dvh::from_samples(samples).expect("finite sample");
    assert!((dvh.mean().into_base() - 70.25_f64).abs() < 1e-10);
    assert_eq!(dvh.d95().into_base(), 70.);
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
            origin: [Length::from_unit::<Millimeter>(0.); 3],
            direction: [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            spacing: [Length::from_unit::<Millimeter>(1.); 3],
        },
        10,
        &ritk_io::StoredPaddingMask::new(0),
    )
    .expect("analytics");
    assert_eq!(analytics.voxel_count, 9);
    assert_eq!(analytics.mean_dose.into_base(), 6.0);
    assert_eq!(analytics.min_dose.into_base(), 4.0);
    assert_eq!(analytics.max_dose.into_base(), 8.0);
}

fn square(lo: f64, hi: f64) -> Vec<[f64; 2]> {
    vec![[lo, lo], [lo, hi], [hi, hi], [hi, lo]]
}

#[test]
fn ring_mask_and_independent_dose_oracle() {
    let outer = square(-0.5, 3.5);
    let inner = square(0.5, 2.5);
    let expected = [
        true, true, true, true, true, false, false, true, true, false, false, true, true, true,
        true, true,
    ];
    for kind in [
        ContourGeometricType::ClosedPlanar,
        ContourGeometricType::ClosedPlanarXor,
    ] {
        let mut structures = square_roi();
        structures.rois[0].contours = [&inner, &outer]
            .map(|points| RtContour {
                geometric_type: kind,
                points: points.iter().map(|&[r, c]| [c, r, 0.]).collect(),
            })
            .to_vec();
        let mut dose = uniform_dose_3x3();
        dose.rows = 4;
        dose.cols = 4;
        dose.dose_gy = expected
            .map(|in_ring| if in_ring { 60. } else { 10. })
            .to_vec();
        let grid = VolumeGeometry {
            shape: [1, 4, 4],
            origin: [Length::from_unit::<Millimeter>(0.); 3],
            direction: [0., 0., 1., 0., 1., 0., 1., 0., 0.],
            spacing: [Length::from_unit::<Millimeter>(1.); 3],
        };
        let (_, mask) = structures.rois[0]
            .rasterized_planes(grid.shape, grid.origin, grid.direction, grid.spacing)
            .expect("valid planes")
            .next()
            .expect("one slice");
        assert_eq!(mask, expected);
        let analyze = |dose: &RtDoseGrid| {
            compute_roi_dose_analytics(
                &structures,
                dose,
                1,
                grid,
                60,
                &ritk_io::StoredPaddingMask::new(0),
            )
        };
        let result = analyze(&dose).expect("ring");
        assert_eq!((result.voxel_count, result.missing_voxels), (12, 0));
        assert_eq!(result.mean_dose.into_base(), 60.);
        assert_eq!(result.d95.into_base(), 60.);
        assert_eq!(result.curve[60].volume_fraction_ge.into_base(), 1.);
        assert!(result
            .curve
            .windows(2)
            .all(|w| w[0].volume_fraction_ge >= w[1].volume_fraction_ge));
        dose.dose_gy[0] = f64::NAN;
        assert_eq!(analyze(&dose).expect("partial").missing_voxels, 1);
        dose.dose_gy[1] = -1.0;
        let partial = analyze(&dose).expect("partial");
        assert_eq!((partial.voxel_count, partial.missing_voxels), (10, 2));
        assert_eq!(partial.min_dose.into_base(), 60.0);
        assert_eq!(partial.curve[60].volume_fraction_ge.into_base(), 1.0);
        dose.dose_type = RtDoseType::Error;
        assert!(analyze(&dose).is_none());
    }
}

#[test]
fn exact_curve_includes_tied_maximum_and_excludes_invalid_physical_samples() {
    let samples = [0.0, 0.25, 0.49, 1.0, 1.0, -0.5, f64::NAN, f64::INFINITY];
    let eligible: Vec<_> = samples
        .into_iter()
        .map(AbsorbedDose::from_base)
        .filter(|&dose| valid_physical_dose(dose))
        .collect();
    assert_eq!(eligible.len(), 5);
    let dvh = Dvh::from_samples(eligible).expect("finite physical doses");
    let curve = exact_dvh_curve(&dvh, 4);
    for (point, expected) in curve.iter().zip([1.0, 0.8, 0.4, 0.4, 0.4]) {
        assert!((point.volume_fraction_ge.into_base() - expected).abs() < 1e-12);
    }
    assert_eq!(curve[4].dose.into_base(), 1.0);
    assert_eq!(dvh.count(), 5);
}
