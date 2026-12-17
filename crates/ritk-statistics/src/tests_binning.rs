//! `BinGrid` policies (#1468): one bin index for every ritk histogram.

use super::{BinGrid, ClampOutOfRange, DropOutOfRange};
use crate::StatisticsError;

#[test]
fn uniform_edges_close_the_last_bin() {
    let grid = BinGrid::<DropOutOfRange>::uniform(0.0, 4.0, 4).expect("valid");
    let counts: Vec<u64> = grid.count([0.0, 0.999, 1.0, 3.999, 4.0]);
    assert_eq!(counts, vec![2, 1, 0, 2]);
}

#[test]
fn drop_and_clamp_differ_only_outside_the_range() {
    // A CT slice over a [-160, 240] HU window: air and bone are outside.
    let samples = [-1000.0, -160.0, 0.0, 240.0, 1500.0];
    let drop = BinGrid::<DropOutOfRange>::uniform(-160.0, 240.0, 4).expect("valid");
    let clamp = BinGrid::<ClampOutOfRange>::uniform(-160.0, 240.0, 4).expect("valid");
    assert_eq!(drop.count::<u64>(samples), vec![1, 1, 0, 1]);
    assert_eq!(clamp.count::<u64>(samples), vec![2, 1, 0, 2]);
}

#[test]
fn non_finite_samples_are_never_binned() {
    let grid = BinGrid::<ClampOutOfRange>::uniform(0.0, 1.0, 2).expect("valid");
    assert_eq!(grid.index(f32::NAN), None);
    assert_eq!(grid.index(f32::INFINITY), None);
    assert_eq!(grid.count::<u32>([f32::NAN, 0.25, 0.75]), vec![1, 1]);
}

#[test]
fn edge_samples_land_in_their_own_bin() {
    // 4000 one-HU bins over a CT range: each left edge opens its bin.
    let (min, max, bins) = (-1024.0_f32, 2976.0_f32, 4000_usize);
    let grid = BinGrid::<DropOutOfRange>::uniform(min, max, bins).expect("valid");
    for k in 0..bins {
        assert_eq!(grid.index(min + k as f32), Some(k), "edge {k}");
    }
}

#[test]
fn max_is_counted_when_the_width_does_not_divide_the_span() {
    let grid = BinGrid::<DropOutOfRange>::uniform(0.1, 0.7, 3).expect("valid");
    assert_eq!(grid.index(0.7), Some(2));
}

#[test]
fn explicit_width_widens_the_upper_edge() {
    let grid = BinGrid::<DropOutOfRange>::with_width(0.0, 0.5, 4).expect("valid");
    assert_eq!(grid.index(2.0), Some(3));
    assert_eq!(grid.index(2.01), None);
}

#[test]
fn invalid_grids_are_rejected() {
    assert!(BinGrid::<DropOutOfRange>::uniform(0.0, 1.0, 0).is_err());
    assert!(BinGrid::<DropOutOfRange>::uniform(1.0, 1.0, 4).is_err());
    assert!(BinGrid::<DropOutOfRange>::uniform(f32::NAN, 1.0, 4).is_err());
    for width in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = BinGrid::<DropOutOfRange>::with_width(0.0, width, 4).expect_err("bad width");
        assert!(
            matches!(err, StatisticsError::InvalidBinWidth { .. }),
            "width {width}: {err:?}"
        );
    }
}
