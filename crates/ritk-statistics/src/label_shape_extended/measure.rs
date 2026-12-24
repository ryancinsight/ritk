//! Shape attributes of one label from its runs alone (`ShapeLabelMapFilter`
//! on one label object), shared by the image path and label maps.

use std::f64::consts::PI;
use std::ops::Range;

use aequitas::systems::si::quantities::{Area, Length};
use aequitas::systems::si::units::{Millimeter, SquareMillimeter};
use ritk_spatial::{Point, Spacing};

use super::moments::{moments, Moments};
use super::LabelShapeStatisticsExtended;
use super::Rows;
use super::{feret_diameter, perimeter_from_intercepts};
use crate::StatisticsError;

/// Extended shape statistics of the voxels in `runs`, flat ranges into a
/// row-major `[Z, Y, X]` grid (`ShapeLabelMapFilter` on one label object's
/// lines); `None` when the runs hold no voxel.
///
/// Runs must be disjoint and may come in any order; a run that crosses a row
/// end continues on the next row. Count, centroid, perimeter, Feret diameter
/// and the equivalent-sphere attributes equal
/// [`compute_label_shape_statistics_extended_from_slices`](super::compute_label_shape_statistics_extended_from_slices) on the painted
/// voxels exactly; the moment-derived attributes come from exact integer
/// moment sums, so they do not depend on run order either.
///
/// # Errors
/// [`StatisticsError::GridTooLarge`] if `Z·Y·X` overflows `usize`, and
/// [`StatisticsError::RunOutOfBounds`] if a non-empty run ends past the
/// grid's last voxel, as
/// [`label_intensity_statistics_of_runs`](crate::label_intensity_statistics_of_runs)
/// rejects a run that leaves its intensity buffer.
pub fn label_shape_statistics_extended_of_runs(
    label: u32,
    runs: impl IntoIterator<Item = Range<usize>>,
    dims: [usize; 3],
    spacing: &Spacing<3>,
) -> Result<Option<LabelShapeStatisticsExtended>, StatisticsError> {
    Ok(shape_of_rows(
        label,
        &Rows::new(runs, dims)?,
        spacing.to_array(),
    ))
}

/// Shape statistics of one label's runs; `None` when empty.
pub(super) fn shape_of_rows(
    label: u32,
    rows: &Rows,
    spacing: [f64; 3],
) -> Option<LabelShapeStatisticsExtended> {
    let n = rows.count();
    if n == 0 {
        return None;
    }
    let [spc_z, spc_y, spc_x] = spacing;
    let Moments {
        centroid,
        principal,
        elongation,
        flatness,
    } = moments(&rows.moment_sums(), spacing);

    let hull_phys: Vec<[f64; 3]> = rows
        .hull_candidates()
        .into_iter()
        .map(|[z, y, x]| [z as f64 * spc_z, y as f64 * spc_y, x as f64 * spc_x])
        .collect();
    let feret = feret_diameter(&hull_phys);
    let perimeter = perimeter_from_intercepts(&rows.crofton_intercepts(), spacing);

    let volume_physical = n as f64 * spc_z * spc_y * spc_x;
    let equivalent_spherical_radius = (3.0 * volume_physical / (4.0 * PI)).cbrt();
    let equivalent_spherical_perimeter =
        4.0 * PI * equivalent_spherical_radius * equivalent_spherical_radius;
    let roundness = if perimeter > 0.0 {
        equivalent_spherical_perimeter / perimeter
    } else {
        0.0
    };

    Some(LabelShapeStatisticsExtended {
        label,
        count: n,
        perimeter: Area::from_unit::<SquareMillimeter>(perimeter),
        roundness,
        flatness,
        elongation,
        feret_diameter: Length::from_unit::<Millimeter>(feret),
        equivalent_spherical_radius: Length::from_unit::<Millimeter>(equivalent_spherical_radius),
        equivalent_spherical_perimeter: Area::from_unit::<SquareMillimeter>(
            equivalent_spherical_perimeter,
        ),
        principal_moments: principal.map(Area::from_unit::<SquareMillimeter>),
        centroid: Point::new(centroid),
    })
}
