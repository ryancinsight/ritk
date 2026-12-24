//! Shape attributes of one label from its runs alone (`ShapeLabelMapFilter`
//! on one label object), shared by the image path and label maps.

use std::f64::consts::PI;
use std::ops::Range;

use aequitas::systems::si::quantities::{Area, Length};
use aequitas::systems::si::units::{Millimeter, SquareMillimeter};
use ritk_spatial::{Point, Spacing};

use super::rows::Rows;
use super::LabelShapeStatisticsExtended;
use super::{feret_from_boundary, perimeter_from_intercepts, sym3_eigenvalues};

/// Extended shape statistics of the voxels in `runs`, flat ranges into a
/// row-major `[Z, Y, X]` grid (`ShapeLabelMapFilter` on one label object's
/// lines); `None` when the runs hold no voxel.
///
/// Runs must be disjoint and may come in any order; a run that crosses a row
/// end continues on the next row. Count, centroid, perimeter, Feret diameter
/// and the equivalent-sphere attributes equal
/// [`compute_label_shape_statistics_extended_from_slices`](super::compute_label_shape_statistics_extended_from_slices) on the painted
/// voxels exactly; the moment-derived attributes agree to rounding of the
/// closed-form per-run sums (relative 1e-12 on the test volumes).
#[must_use]
pub fn label_shape_statistics_extended_of_runs(
    label: u32,
    runs: impl IntoIterator<Item = Range<usize>>,
    dims: [usize; 3],
    spacing: &Spacing<3>,
) -> Option<LabelShapeStatisticsExtended> {
    shape_of_rows(label, &Rows::new(runs, dims), spacing.to_array())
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
    let centroid = rows.centroid();
    let [m00, m11, m22, m01, m02, m12] = rows.central_moments(centroid, spacing);
    let eigs = sym3_eigenvalues(m00, m11, m22, m01, m02, m12);
    let [lambda0, lambda1, lambda2] = eigs;

    // ITK ShapeLabelObject convention: principal moments ascending
    // [λ0 ≤ λ1 ≤ λ2], both ratios over ADJACENT moments and ≥ 1:
    //   elongation = √(λ2 / λ1),  flatness = √(λ1 / λ0).
    // For a solid ellipsoid with semi-axes a ≥ b ≥ c these are a/b and b/c.
    let elongation = if lambda1 <= 0.0 {
        1.0
    } else {
        (lambda2 / lambda1).sqrt()
    };
    let flatness = if lambda0 <= 0.0 {
        1.0
    } else {
        (lambda1 / lambda0).sqrt()
    };

    let boundary_phys: Vec<[f64; 3]> = rows
        .boundary_voxels()
        .into_iter()
        .map(|[z, y, x]| [z as f64 * spc_z, y as f64 * spc_y, x as f64 * spc_x])
        .collect();
    let feret = feret_from_boundary(&boundary_phys);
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
        principal_moments: eigs.map(Area::from_unit::<SquareMillimeter>),
        centroid: Point::new(centroid),
    })
}
