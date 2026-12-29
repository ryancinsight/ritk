//! Hand-derived stack measurements for #1570. Every expected value below is
//! computed in the comment beside it from the synthetic plane geometry.

use super::{
    CtStackGeometry, CtStackPolicy, CtTrajectoryPolicy, OutOfFieldFill, PixelPaddingPolicy,
};
use crate::format::dicom::reader::types::{DicomReadMetadata, DicomSliceMetadata};
use aequitas::systems::ct::StandardHu;
use aequitas::systems::si::quantities::{Angle, Length};
use aequitas::systems::si::units::{Degree, Millimeter};
use arrayvec::ArrayString;

const AXIAL: [f64; 6] = [1., 0., 0., 0., 1., 0.];

fn stack(modality: &str, iop: [f64; 6], positions: &[[f64; 3]]) -> DicomReadMetadata {
    DicomReadMetadata {
        modality: ArrayString::from(modality).ok(),
        slices: positions
            .iter()
            .map(|&p| DicomSliceMetadata {
                image_position_patient: Some(p.map(Length::from_unit::<Millimeter>)),
                image_orientation_patient: Some(iop),
                pixel_spacing: Some([0.5, 0.5].map(Length::from_unit::<Millimeter>)),
                ..DicomSliceMetadata::default()
            })
            .collect(),
        ..DicomReadMetadata::default()
    }
}

fn deg(angle: Angle) -> f64 {
    angle.in_unit::<Degree>()
}

fn mm(length: Length) -> f64 {
    length.in_unit::<Millimeter>()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

/// A 20° gantry tilt about the row axis: IOP column `(0, cos θ, −sin θ)`,
/// table travel 2.5 mm along +S. The normal is `(0, sin θ, cos θ)`, so
/// planes are `2.5 cos θ` apart, the step `(0, 0, 2.5)` has the in-plane
/// component `2.5·(−sin θ)` along the column axis, and the shear toward
/// increasing row index is `atan2(−2.5 sin θ, 2.5 cos θ) = −θ`. The plane
/// itself is `acos(cos θ) = θ` oblique to the transverse plane.
#[test]
fn gantry_tilt_measures_shear_obliquity_and_nominal_agreement() {
    let theta = 20_f64.to_radians();
    let iop = [1., 0., 0., 0., theta.cos(), -theta.sin()];
    let positions: Vec<_> = (0..10).map(|k| [0., 0., 2.5 * f64::from(k)]).collect();
    let mut meta = stack("CT", iop, &positions);
    for slice in &mut meta.slices {
        slice.gantry_tilt = Some(Angle::from_unit::<Degree>(20.));
    }
    let report = CtStackGeometry::measure(&meta).expect("tilted CT stack");
    assert_eq!(report.plane_count, 10);
    let [column, row] = report.shear.map(deg);
    close(column, 0.);
    close(row, -20.);
    close(deg(report.shear_magnitude), 20.);
    close(deg(report.plane_obliquity), 20.);
    close(mm(report.nominal_spacing), 2.5 * theta.cos());
    close(mm(report.spacing_range[0]), 2.5 * theta.cos());
    close(mm(report.spacing_range[1]), 2.5 * theta.cos());
    assert!(mm(report.max_trajectory_residual) < 1e-9);
    assert!(!report.irregular_depth);
    assert_eq!(report.nominal_tilt_disagrees, Some(false));
    close(deg(report.nominal_gantry_tilt.expect("tilt")), 20.);
    // A 25° nominal tag differs from the measured 20° by more than 1°.
    meta.slices[3].gantry_tilt = Some(Angle::from_unit::<Degree>(-25.));
    let report = CtStackGeometry::measure(&meta).expect("tilted CT stack");
    assert_eq!(report.nominal_tilt_disagrees, Some(true));
}

/// Origins (0,0,0), (0,1,2), (0,2,4) on an axial basis advance 1 mm along
/// the IOP column direction per 2 mm of depth: shear `atan(1/2) = 26.565°`
/// toward increasing row index, on a straight line (residual 0).
#[test]
fn straight_shear_has_no_residual() {
    let meta = stack("CT", AXIAL, &[[0., 2., 4.], [0., 0., 0.], [0., 1., 2.]]);
    let report = CtStackGeometry::measure(&meta).expect("sheared CT stack");
    let [column, row] = report.shear.map(deg);
    close(column, 0.);
    close(row, 0.5_f64.atan().to_degrees());
    close(deg(report.plane_obliquity), 0.);
    assert!(mm(report.max_trajectory_residual) < 1e-12);
    assert!(report.nominal_tilt_disagrees.is_none());
}

/// Planes at z = 0, 2, 4, 7: gaps 2, 2, 3, median 2, deviation 50 % > 1 %.
#[test]
fn irregular_depth_reports_range_and_median_spacing() {
    let meta = stack(
        "CT",
        AXIAL,
        &[[0., 0., 0.], [0., 0., 2.], [0., 0., 4.], [0., 0., 7.]],
    );
    let report = CtStackGeometry::measure(&meta).expect("irregular CT stack");
    assert!(report.irregular_depth);
    close(mm(report.nominal_spacing), 2.);
    close(mm(report.spacing_range[0]), 2.);
    close(mm(report.spacing_range[1]), 3.);
    assert!(mm(report.max_trajectory_residual) < 1e-12);
}

/// Origins (0,0,0), (0,1,2), (0,0,4): the trajectory through the first and
/// last origin is the z axis, so the middle origin is 1 mm off it. The gate's
/// default tolerance is `min(0.05, 1 % · 2) = 0.02 mm`.
#[test]
fn residual_gate_rejects_a_bent_trajectory_that_projection_admits() {
    let meta = stack("CT", AXIAL, &[[0., 0., 0.], [0., 1., 2.], [0., 0., 4.]]);
    let report = CtStackGeometry::measure(&meta).expect("bent CT stack");
    close(mm(report.max_trajectory_residual), 1.);
    close(mm(report.default_residual_tolerance()), 0.02);
    let project = CtStackPolicy::default();
    assert!(project.admit(&meta, Some(&report)).is_ok());
    let gate = |tolerance| CtStackPolicy {
        trajectory: CtTrajectoryPolicy::ResidualGate { tolerance },
        ..CtStackPolicy::default()
    };
    let error = gate(None)
        .admit(&meta, Some(&report))
        .expect_err("1 mm > 0.02 mm");
    assert!(error.to_string().contains("1.0000 mm"), "{error}");
    let loose = Some(Length::from_unit::<Millimeter>(1.5));
    assert!(gate(loose).admit(&meta, Some(&report)).is_ok());
    // The gate cannot vouch for a CT stack it cannot measure.
    assert!(gate(None).admit(&meta, None).is_err());
}

#[test]
fn unmeasurable_or_non_ct_stacks_have_no_report() {
    let planes = [[0., 0., 0.], [0., 0., 2.]];
    assert!(CtStackGeometry::measure(&stack("MR", AXIAL, &planes)).is_none());
    assert!(CtStackGeometry::measure(&stack("CT", AXIAL, &planes[..1])).is_none());
    let mut missing = stack("CT", AXIAL, &planes);
    missing.slices[1].image_position_patient = None;
    assert!(CtStackGeometry::measure(&missing).is_none());
    let mut rotated = stack("CT", AXIAL, &planes);
    rotated.slices[1].image_orientation_patient = Some([0., 1., 0., 1., 0., 0.]);
    assert!(CtStackGeometry::measure(&rotated).is_none());
    let coincident = stack("CT", AXIAL, &[[0., 0., 0.], [0., 1., 0.]]);
    assert!(CtStackGeometry::measure(&coincident).is_none());
}

#[test]
fn fill_defaults_to_the_modality_air_value() {
    assert_eq!(OutOfFieldFill::default().value_for(Some("CT")), Ok(-1000.));
    assert_eq!(crate::ct_air().into_hu(), -1000.);
    assert_eq!(OutOfFieldFill::default().value_for(Some("MR")), Ok(0.));
    let hu = StandardHu::try_from_hu(-1024.).expect("finite");
    assert_eq!(
        OutOfFieldFill::Hounsfield(hu).value_for(Some("CT")),
        Ok(-1024.)
    );
    assert_eq!(OutOfFieldFill::Value(3.5).value_for(None), Ok(3.5));
}

/// Only CT is calibrated in HU (PS3.3 C.11.1.1.2), so a Hounsfield fill on
/// any other series is a typed error rather than a silent HU write.
#[test]
fn hounsfield_fill_is_rejected_outside_ct() {
    let hu = OutOfFieldFill::Hounsfield(crate::ct_air());
    for modality in [Some("MR"), Some("PT"), None] {
        let error = hu.value_for(modality).expect_err("not CT");
        assert_eq!(error.modality.as_deref(), modality);
        let padding = PixelPaddingPolicy::Fill(hu).value_for(modality);
        assert_eq!(padding, Err(error));
    }
    assert_eq!(
        PixelPaddingPolicy::default().value_for(Some("MR")),
        Ok(None)
    );
    let air = PixelPaddingPolicy::Fill(OutOfFieldFill::ModalityAir);
    assert_eq!(air.value_for(Some("CT")), Ok(Some(-1000.)));
}
