//! RTSTRUCT rasterization in the target grid's continuous index frame.
use super::{ContourGeometricType, RtRoiInfo};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
struct RasterPolygon {
    vertices_rc: Vec<[f64; 2]>,
    row_min: usize,
    row_max: usize,
    col_min: usize,
    col_max: usize,
}

impl RtRoiInfo {
    /// Stream one row-major ROI mask per occupied target slice.
    ///
    /// Shape and spacing are in tensor order (depth, row, column). Direction
    /// columns map tensor axes to patient coordinates. Integer indices are
    /// voxel centres. Explicit XOR uses parity. Legacy strictly nested planar
    /// contours alternate holes and islands, preserving non-nested unions.
    /// Returns None for invalid geometry, mixed XOR, or no eligible planes.
    pub fn rasterized_planes(
        &self,
        shape: [usize; 3],
        origin: [Length; 3],
        vol_direction: [f64; 9],
        spacing: [Length; 3],
    ) -> Option<impl Iterator<Item = (usize, Vec<bool>)>> {
        let vol_origin = origin.map(|v| v.in_unit::<Millimeter>());
        let vol_spacing = spacing.map(|v| v.in_unit::<Millimeter>());
        let roi = self;
        if roi.has_mixed_xor()
            || !vol_origin.iter().all(|x| x.is_finite())
            || vol_spacing.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return None;
        }
        let xor = roi.contours.first()?.geometric_type == ContourGeometricType::ClosedPlanarXor;
        let inverse = gaia_cartesian::invert_direction(
            core::array::from_fn(|i| core::array::from_fn(|j| vol_direction[3 * i + j])),
            1e-12,
        )?;

        let [depth, rows, cols] = shape;
        depth.checked_mul(rows)?.checked_mul(cols)?;
        if depth == 0 || rows == 0 || cols == 0 {
            return None;
        }

        let grid_origin = origin.map(|x| gaia_cartesian::WorldPosition::from_base(x.into_base()));
        let grid_spacing = spacing.map(|x| gaia_cartesian::AxisSpacing::from_base(x.into_base()));
        let mut polygons_by_slice: BTreeMap<usize, Vec<RasterPolygon>> = BTreeMap::new();
        for contour in &roi.contours {
            if !contour.geometric_type.is_closed() {
                continue;
            }

            if contour.points.len() < 3 || contour.points.iter().flatten().any(|v| !v.is_finite()) {
                return None;
            }
            let voxels: Vec<[f64; 3]> = contour
                .points
                .iter()
                .map(|p| {
                    let point = p.map(|mm| {
                        let position = Length::from_unit::<Millimeter>(mm);
                        gaia_cartesian::WorldPosition::from_base(position.into_base())
                    });
                    gaia_cartesian::world_to_index(point, grid_origin, grid_spacing, &inverse)
                })
                .collect();

            if voxels.iter().flatten().any(|v| !v.is_finite()) {
                return None;
            }

            let z_mean = voxels.iter().map(|v| v[0]).sum::<f64>() / voxels.len() as f64;
            let z_dev = voxels
                .iter()
                .map(|v| (v[0] - z_mean).abs())
                .fold(0.0_f64, f64::max);
            if z_dev > 0.75 {
                return None;
            }

            let z_idx_i64 = z_mean.round() as i64;
            if z_idx_i64 < 0 || z_idx_i64 >= depth as i64 {
                continue;
            }
            let z_idx = z_idx_i64 as usize;

            let vertices_rc: Vec<[f64; 2]> = voxels.into_iter().map(|v| [v[1], v[2]]).collect();
            if let Some(polygon) = build_raster_polygon(vertices_rc, rows, cols) {
                polygons_by_slice.entry(z_idx).or_default().push(polygon);
            }
        }

        if polygons_by_slice.is_empty() {
            return None;
        }

        Some(
            polygons_by_slice
                .into_iter()
                .map(move |(z, polygons)| (z, rasterize(&polygons, rows, cols, xor))),
        )
    }
}
fn build_raster_polygon(
    vertices_rc: Vec<[f64; 2]>,
    rows: usize,
    cols: usize,
) -> Option<RasterPolygon> {
    if vertices_rc.len() < 3 {
        return None;
    }
    let mut row_min_f = f64::INFINITY;
    let mut row_max_f = f64::NEG_INFINITY;
    let mut col_min_f = f64::INFINITY;
    let mut col_max_f = f64::NEG_INFINITY;
    for vertex in &vertices_rc {
        row_min_f = row_min_f.min(vertex[0]);
        row_max_f = row_max_f.max(vertex[0]);
        col_min_f = col_min_f.min(vertex[1]);
        col_max_f = col_max_f.max(vertex[1]);
    }
    if !row_min_f.is_finite()
        || !row_max_f.is_finite()
        || !col_min_f.is_finite()
        || !col_max_f.is_finite()
    {
        return None;
    }

    let row_min = row_min_f.floor().max(0.0) as usize;
    let row_max = row_max_f.ceil().max(0.0) as usize;
    let col_min = col_min_f.floor().max(0.0) as usize;
    let col_max = col_max_f.ceil().max(0.0) as usize;

    if row_min >= rows || col_min >= cols {
        return None;
    }

    Some(RasterPolygon {
        vertices_rc,
        row_min,
        row_max: row_max.min(rows.saturating_sub(1)),
        col_min,
        col_max: col_max.min(cols.saturating_sub(1)),
    })
}

fn point_in_polygon(row: f64, col: f64, polygon_rc: &[[f64; 2]]) -> bool {
    let n = polygon_rc.len();
    if n < 3 {
        return false;
    }

    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let yi = polygon_rc[i][0];
        let xi = polygon_rc[i][1];
        let yj = polygon_rc[j][0];
        let xj = polygon_rc[j][1];

        // DICOM includes points on the contour, including the channel of a keyhole.
        if row >= yi.min(yj)
            && row <= yi.max(yj)
            && col >= xi.min(xj)
            && col <= xi.max(xj)
            && (col - xi) * (yj - yi) == (row - yi) * (xj - xi)
        {
            return true;
        }
        let intersects =
            ((yi > row) != (yj > row)) && (col < (xj - xi) * (row - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Strict geometric containment for legacy CLOSED_PLANAR rings. Shared
/// boundaries, duplicates and crossing contours do not define parentage.
fn encloses(outer: &RasterPolygon, inner: &RasterPolygon) -> bool {
    let a = &outer.vertices_rc;
    let b = &inner.vertices_rc;
    if !point_in_polygon(b[0][0], b[0][1], a) {
        return false;
    }
    let side = |u: [f64; 2], v: [f64; 2], p: [f64; 2]| {
        (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0])
    };
    for (&u, &v) in a.iter().zip(a.iter().cycle().skip(1)) {
        for (&p, &q) in b.iter().zip(b.iter().cycle().skip(1)) {
            if (0..2).any(|i| u[i].max(v[i]) < p[i].min(q[i]) || p[i].max(q[i]) < u[i].min(v[i])) {
                continue;
            }
            if side(u, v, p) * side(u, v, q) <= 0. && side(p, q, u) * side(p, q, v) <= 0. {
                return false;
            }
        }
    }
    true
}

/// Explicit XOR toggles every covered centre. For legacy planar rings paint
/// outer contours first, then alternating holes and islands by nesting depth.
/// Equal-depth intersections are unions, independent of winding and input order.
fn rasterize(polygons: &[RasterPolygon], rows: usize, cols: usize, xor: bool) -> Vec<bool> {
    let mut mask = vec![false; rows * cols];
    let mut order: Vec<_> = polygons.iter().collect();
    order.sort_by(|a, b| {
        let span = |p: &RasterPolygon| {
            let (lo, hi) = p
                .vertices_rc
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v[0]), hi.max(v[0]))
                });
            hi - lo
        };
        span(b).total_cmp(&span(a))
    });
    let mut depths = vec![0usize; order.len()];
    if !xor {
        for (i, p) in order.iter().enumerate() {
            depths[i] = (0..i)
                .filter(|&j| encloses(order[j], p))
                .map(|j| depths[j] + 1)
                .max()
                .unwrap_or(0);
        }
    }
    let mut layers: Vec<_> = depths.into_iter().zip(order).collect();
    layers.sort_by_key(|(depth, _)| *depth);
    for (depth, p) in layers {
        for r in p.row_min..=p.row_max {
            for c in p.col_min..=p.col_max {
                if point_in_polygon(r as f64, c as f64, &p.vertices_rc) {
                    let cell = &mut mask[r * cols + c];
                    *cell = if xor { !*cell } else { depth % 2 == 0 };
                }
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn point_in_polygon_square() {
        let poly = vec![[0.0, 0.0], [0.0, 3.0], [3.0, 3.0], [3.0, 0.0]];
        assert!(point_in_polygon(1.5, 1.5, &poly));
        assert!(!point_in_polygon(4.0, 4.0, &poly));
    }

    fn square(lo: f64, hi: f64) -> Vec<[f64; 2]> {
        vec![[lo, lo], [lo, hi], [hi, hi], [hi, lo]]
    }

    #[test]
    fn winding_islands_duplicates_and_partial_overlap() {
        let poly = |v| build_raster_polygon(v, 5, 5).expect("polygon");
        let mut triangle = vec![[-0.5, -0.5], [-0.5, 4.5], [4.5, -0.5]];
        let mask = rasterize(&[poly(triangle.clone())], 5, 5, false);
        triangle.reverse();
        assert_eq!(mask, rasterize(&[poly(triangle)], 5, 5, false));
        let pair = [poly(square(-0.5, 2.5)), poly(square(1.5, 4.5))];
        let count = |polygons: &[RasterPolygon], xor| {
            rasterize(polygons, 5, 5, xor)
                .into_iter()
                .filter(|&c| c)
                .count()
        };
        assert_eq!(count(&pair, false), 17);
        assert_eq!(count(&pair, true), 16);
        let repeated = [pair[0].clone(), pair[0].clone()];
        assert_eq!(count(&repeated, false), 9);
        assert_eq!(count(&repeated, true), 0);
        let island = [
            poly(square(1.5, 2.5)),
            poly(square(-0.5, 4.5)),
            poly(square(0.5, 3.5)),
        ];
        assert_eq!(count(&island, false), 17);
        assert_eq!(count(&island, true), 17);
        let keyhole = poly(vec![
            [-0.5, -0.5],
            [-0.5, 4.5],
            [4.5, 4.5],
            [4.5, -0.5],
            [-0.5, -0.5],
            [0.5, 0.5],
            [3.5, 0.5],
            [3.5, 3.5],
            [0.5, 3.5],
            [0.5, 0.5],
        ]);
        assert_eq!(count(&[keyhole], false), 16);
    }
}
