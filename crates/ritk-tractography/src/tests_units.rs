//! Unit-typing and parity tests for `TractographyConfig` (`Refs #1347`).

use std::f64::consts::FRAC_PI_3;

use aequitas::systems::si::quantities::{Angle, Length};
use aequitas::systems::si::units::{Degree, Meter, Millimeter, Radian};
use ritk_spatial::{Point, Vector};

use crate::{euler_tractography, TrackingDirection, TractographyConfig, TractographyError};

#[test]
fn typed_config_matches_raw_mm_degree_config_and_tracking() {
    let typed = TractographyConfig::from_quantities(
        Length::from_unit::<Millimeter>(0.5),
        8,
        Angle::from_unit::<Degree>(60.0),
        TrackingDirection::Forward,
    )
    .expect("valid typed config");
    let raw = TractographyConfig::new(0.5, 8, 60.0, TrackingDirection::Forward)
        .expect("valid raw config");

    assert!((typed.step_size() - raw.step_size()).abs() < 1.0e-15);
    assert!((typed.max_turn_degrees() - raw.max_turn_degrees()).abs() < 1.0e-12);
    assert!((typed.max_turn().in_unit::<Radian>() - FRAC_PI_3).abs() < 1.0e-15);

    let seeds = [Point::new([0.0, 0.0, 0.0])];
    let field = |_point: &Point<3>| Some(Vector::new([1.0, 0.0, 0.0]));
    let typed_res = euler_tractography(&seeds, typed, field).expect("typed tracking succeeds");
    let raw_res = euler_tractography(&seeds, raw, field).expect("raw tracking succeeds");
    assert_eq!(
        typed_res.streamlines()[0].geometry().points(),
        raw_res.streamlines()[0].geometry().points()
    );
}

#[test]
fn typed_config_is_unit_independent() {
    let in_meters = TractographyConfig::from_quantities(
        Length::from_unit::<Meter>(1.0e-3),
        10,
        Angle::from_unit::<Radian>(FRAC_PI_3),
        TrackingDirection::Bidirectional,
    )
    .expect("valid SI config");
    assert!((in_meters.step_size() - 1.0).abs() < 1.0e-12);
    assert!((in_meters.max_turn_degrees() - 60.0).abs() < 1.0e-12);
}

#[test]
fn typed_config_rejects_invalid_length_and_angle() {
    let valid_turn = Angle::from_unit::<Degree>(45.0);
    let valid_step = Length::from_unit::<Millimeter>(0.5);

    assert!(matches!(
        TractographyConfig::from_quantities(
            Length::from_unit::<Millimeter>(0.0),
            10,
            valid_turn,
            TrackingDirection::Forward
        ),
        Err(TractographyError::InvalidStepSize { .. })
    ));
    assert!(matches!(
        TractographyConfig::from_quantities(
            valid_step,
            10,
            Angle::from_unit::<Degree>(181.0),
            TrackingDirection::Forward
        ),
        Err(TractographyError::InvalidTurnLimit { .. })
    ));
}
