//! Decoded CT stacks carry their measured geometry, honour the trajectory
//! policy and fill voxels outside the acquired planes (#1570).

use super::fixtures::{image_instance, SERIES};
use crate::{
    decode_dicom_series, decode_dicom_series_with_policy, scan_dicom_part10_bytes, CtStackPolicy,
    CtTrajectoryPolicy, DicomReadBudget, OutOfFieldFill,
};
use aequitas::systems::si::units::{Degree, Millimeter};
use anyhow::Result;

/// Three 2 × 2 axial CT planes of value 10, 20 and 40 with 0.5 mm pixels,
/// 2 mm apart in z, at the given y offsets (mm) along the IOP column axis.
fn scan(y: [u16; 3]) -> Result<crate::ScannedDicomSeries> {
    let make = |n: u16, value, y, z| {
        image_instance(
            Some(SERIES),
            n,
            value,
            "1.2.840.10008.5.1.4.1.1.2",
            "CT",
            [10, y, z],
            None,
        )
    };
    let (a, b, c) = (
        make(1, 10, y[0], 0),
        make(2, 20, y[1], 2),
        make(3, 40, y[2], 4),
    );
    scan_dicom_part10_bytes(&[("a", &a), ("b", &b), ("c", &c)])
}

/// A 1 mm step per plane is 2 rows of 0.5 mm, so plane `k` covers output
/// rows `2k..2k + 2` of a 6-row grid and every other row is out of field:
/// in the `(z·6 + y)·2 + x` layout, index 10 is plane 0 row 5, index 16 is
/// plane 1 row 2 and index 32 is plane 2 row 4; index 24 is plane 2 row 0. The shear toward increasing
/// row index is `atan(1 mm / 2 mm)`.
#[test]
fn sheared_stack_reports_geometry_and_fills_out_of_field_air() -> Result<()> {
    let decoded = decode_dicom_series(scan([20, 21, 22])?, &DicomReadBudget::DEFAULT)?;
    assert_eq!(decoded.shape, [3, 6, 2]);
    assert_eq!([decoded.volume[16], decoded.volume[32]], [20., 40.]);
    assert_eq!([decoded.volume[10], decoded.volume[24]], [-1000., -1000.]);
    assert_eq!(decoded.padding.is_padding(10), Some(true));
    assert_eq!(decoded.padding.is_padding(16), Some(false));
    let stack = decoded.ct_stack.expect("CT stack geometry");
    assert_eq!(stack.plane_count, 3);
    let row = stack.shear[1].in_unit::<Degree>();
    assert!((row - 0.5_f64.atan().to_degrees()).abs() < 1e-9, "{row}");
    assert!(stack.max_trajectory_residual.in_unit::<Millimeter>() < 1e-9);

    let custom = CtStackPolicy::new(CtTrajectoryPolicy::Project, OutOfFieldFill::Value(-5.));
    let filled =
        decode_dicom_series_with_policy(scan([20, 21, 22])?, &DicomReadBudget::DEFAULT, &custom)?;
    assert_eq!([filled.volume[10], filled.volume[16]], [-5., 20.]);
    Ok(())
}

/// The middle plane sits 1 mm off the line through the outer origins. The
/// default gate tolerance is `min(0.05 mm, 1 % · 2 mm) = 0.02 mm`.
#[test]
fn residual_gate_rejects_a_bent_stack_that_projection_reconstructs() -> Result<()> {
    let gate = CtStackPolicy::new(
        CtTrajectoryPolicy::ResidualGate { tolerance: None },
        OutOfFieldFill::ModalityAir,
    );
    let rejected =
        decode_dicom_series_with_policy(scan([20, 21, 20])?, &DicomReadBudget::DEFAULT, &gate);
    assert!(rejected
        .expect_err("bent trajectory")
        .to_string()
        .contains("residual gate"));
    let projected = decode_dicom_series(scan([20, 21, 20])?, &DicomReadBudget::DEFAULT)?;
    let stack = projected.ct_stack.expect("CT stack geometry");
    assert!((stack.max_trajectory_residual.in_unit::<Millimeter>() - 1.).abs() < 1e-9);
    // The straight stack passes the same gate.
    assert!(
        decode_dicom_series_with_policy(scan([20, 21, 22])?, &DicomReadBudget::DEFAULT, &gate)
            .is_ok()
    );
    Ok(())
}
