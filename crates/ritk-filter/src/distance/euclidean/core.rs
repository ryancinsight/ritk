//! Image policy stays in RITK. Coeus owns the separable transform.
#![forbid(unsafe_code)]

use coeus_spatial::{Grid3, Measure};

pub(super) fn transform(
    fg: &[bool],
    dims: [usize; 3],
    spacing: [f64; 3],
    measure: Measure,
) -> Vec<f32> {
    if fg.is_empty() {
        return Vec::new();
    }
    let grid = Grid3::new(dims, spacing).expect("validated physical image geometry");
    coeus_spatial::distance_map(fg, grid, measure).expect("one label per image voxel")
}

pub(crate) fn euclidean_dt(fg: &[bool], dims: [usize; 3], spacing: [f64; 3]) -> Vec<f32> {
    euclidean_dt_with_measure(
        fg,
        dims,
        spacing,
        crate::distance::DistanceMeasure::Euclidean,
    )
}

pub(crate) fn euclidean_dt_with_measure(
    fg: &[bool],
    dims: [usize; 3],
    spacing: [f64; 3],
    measure: crate::distance::DistanceMeasure,
) -> Vec<f32> {
    use crate::distance::DistanceMeasure;
    transform(
        fg,
        dims,
        spacing,
        match measure {
            DistanceMeasure::Squared => Measure::Squared,
            DistanceMeasure::Euclidean => Measure::Euclidean,
        },
    )
}
