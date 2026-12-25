//! Extended label shape statistics for 3-D label maps.
//!
//! # Mathematical Specification
//!
//! Given label map L\[z,y,x\] of shape \[Z,Y,X\] with voxel spacing s = \[sz,sy,sx\]:
//!
//! For each non-zero label k with voxel set V_k = { (z,y,x) : L=k }, |V_k|=N:
//!
//! **Centroid** (voxel coordinates):
//!   cz = (1/N) Σ z_i,  cy = (1/N) Σ y_i,  cx = (1/N) Σ x_i
//!
//! **Inertia tensor** (second central moments, physical coordinates):
//!   p = [(z−cz)·sz, (y−cy)·sy, (x−cx)·sx]
//!   I\[r,c\] = (1/N) Σ_{V_k} p\[r\]·p\[c\],
//! formed exactly in integers as (N·Σab − Σa·Σb)/N² · s_r·s_c.
//!
//! **Principal moments** λ_0 ≤ λ_1 ≤ λ_2: eigenvalues of I from
//! `ritk_spatial::symmetric_eigen_3x3` (Eberly 2014), with a moment at or
//! below 64ε·λ_2 reported as 0, the value ITK's formula has in exact
//! arithmetic (ITK v6.0rc01 and later clamp the moments to ≥ 0; ITK 5.4 does
//! not, so its degenerate-object moments carry rounding noise).
//!
//! **Elongation** = √(λ_2/λ_1) and **flatness** = √(λ_1/λ_0) (ITK
//! convention), ≥ 1 for a solid object; 0 when the denominator is 0, as in
//! ITK: a single slice has flatness 0, a line or a single voxel has both 0.
//!
//! **Feret diameter** (ITK `GetFeretDiameter`): maximum Euclidean distance in
//! physical units between any two surface voxel centres of the region; the
//! farthest pair lies on the convex hull, so only hull candidates are paired.
//!
//! **Perimeter** (ITK `GetPerimeter`): physical surface area via the Crofton
//! formula over the 13 unique directions of the 3-D 26-neighbourhood. For each
//! direction offset `o`, the intercept count is
//!   I_o = Σ_{v∈V_k} ( [v+o ∉ V_k] + [v−o ∉ V_k] )
//! (out-of-bounds counts as background), and
//!   perimeter = 4 · Σ_o ( vol / |o|_phys · I_o / 2 · w_o ),
//! with vol = sz·sy·sx, |o|_phys = ‖(o_x·sx, o_y·sy, o_z·sz)‖, and the Voronoi
//! direction weights w_o (Lindblad/ITK): 0.04577789120476·2 for the 3 axis
//! directions, 0.03698062787608·2 for the 6 face-diagonals, 0.03519563978232·2
//! for the 4 body-diagonals. Float-exact match to ITK/SimpleITK `GetPerimeter`.
//!
//! **Equivalent spherical radius** r_eq = (3·V_phys / 4π)^(1/3);
//! **equivalent spherical perimeter** (surface area) = 4π·r_eq².
//!
//! **Roundness** (ITK `GetRoundness`) = equivalent_spherical_perimeter / perimeter.
//!
//! # Complexity
//! One parallel pass converts the label image to runs along x (R runs, R ≪ N
//! for compact regions). Per label, from its runs alone: centroid and second
//! moments as exact integer sums in closed form (O(R)), Crofton intercepts
//! by interval overlap with neighbouring rows (O(R·log R)), and the Feret
//! scan over the hull candidates — per slice, the 2-D hull vertices of the
//! row end voxels (O(R) to find, O(H²) to pair, H ≪ R). Labels run in
//! parallel.
//! No per-voxel index list or dense grid is built, so a label map's objects
//! are measured from their lines directly.

use aequitas::systems::si::quantities::{Area, Length};
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::Image;
use ritk_spatial::{Point, Spacing};

use crate::runs::label_runs;

mod measure;
mod moments;
mod rows;
pub use measure::label_shape_statistics_extended_of_runs;
use rows::Rows;

// ── Public struct ─────────────────────────────────────────────────────────────

/// Extended shape statistics for a single non-background label region.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelShapeStatisticsExtended {
    /// Integer label (≥1; background=0 excluded).
    pub label: u32,
    /// Voxel count.
    pub count: usize,
    /// Physical surface area via the 13-direction Crofton estimator. The
    /// field keeps ITK's name (`GetPerimeter`), but in 3-D it is an area, and
    /// its type says so.
    pub perimeter: Area,
    /// equivalent_spherical_perimeter / perimeter (ITK `GetRoundness`); 1.0 for a
    /// perfect sphere, < 1 otherwise. 0.0 when perimeter = 0.
    pub roundness: f64,
    /// √(λ_1/λ_0): second-smallest/smallest principal moment ratio (ITK
    /// `ShapeLabelObject::GetFlatness`). ≥ 1, 1.0 = isotropic; 0.0 when
    /// λ_0 = 0 (a planar object: single slice, line or voxel), as ITK.
    pub flatness: f64,
    /// √(λ_2/λ_1): largest/second-largest principal moment ratio (ITK
    /// `ShapeLabelObject::GetElongation`). ≥ 1, 1.0 = isotropic; 0.0 when
    /// λ_1 = 0 (a line or a single voxel), as ITK.
    pub elongation: f64,
    /// Feret diameter: max physical distance between two surface voxels (ITK
    /// `GetFeretDiameter`).
    pub feret_diameter: Length,
    /// Radius of the sphere with the same physical volume: (3·V/4π)^(1/3).
    pub equivalent_spherical_radius: Length,
    /// Surface area of the equivalent-volume sphere: 4π·r_eq² (ITK
    /// `GetEquivalentSphericalPerimeter`, an area despite the name).
    pub equivalent_spherical_perimeter: Area,
    /// Principal second moments [λ_0, λ_1, λ_2] ascending, each an area
    /// (length²); a moment at or below 64ε·λ_2 is reported as exactly 0.
    pub principal_moments: [Area; 3],
    /// Centroid in voxel coordinates.
    pub centroid: Point<3>,
}

// ── Private helpers ───────────────────────────────────────────────────────────

/// The 13 unique directions of the 3-D 26-neighbourhood (one per antipodal
/// pair), each as a `(dz, dy, dx)` offset and its Crofton/Voronoi weight: the
/// 3 axis directions, 6 face-diagonals, then 4 body-diagonals. Weights are the
/// ITK/Lindblad constants (already including ITK's ×2 factor).
pub(crate) const CROFTON_DIRECTIONS: [(i64, i64, i64, f64); 13] = {
    const W_AXIS: f64 = 0.04577789120476 * 2.0;
    const W_FACE: f64 = 0.03698062787608 * 2.0;
    const W_BODY: f64 = 0.03519563978232 * 2.0;
    [
        (0, 0, 1, W_AXIS),
        (0, 1, 0, W_AXIS),
        (1, 0, 0, W_AXIS),
        (0, 1, 1, W_FACE),
        (0, 1, -1, W_FACE),
        (1, 0, 1, W_FACE),
        (1, 0, -1, W_FACE),
        (1, 1, 0, W_FACE),
        (1, -1, 0, W_FACE),
        (1, 1, 1, W_BODY),
        (1, 1, -1, W_BODY),
        (1, -1, 1, W_BODY),
        (1, -1, -1, W_BODY),
    ]
};

/// Physical surface area from the 13 Crofton intercept counts
/// (`Rows::crofton_intercepts`) via the ITK/Lindblad estimator (ITK
/// `GetPerimeter`), float-exact to SimpleITK.
///
/// For each direction offset `o` the intercept count is
/// `I_o = Σ_{v∈label} ([v+o ∉ label] + [v−o ∉ label])` (out-of-bounds counts as
/// background), and `perimeter = 2 · vol · Σ_o (I_o · w_o / |o|_phys)`
/// (the `4 · … · I_o/2` of the ITK formulation folded into `2·`).
fn perimeter_from_intercepts(intercepts: &[u64; 13], spacing: [f64; 3]) -> f64 {
    let [sz, sy, sx] = spacing;
    let vol = sz * sy * sx;
    let sum: f64 = CROFTON_DIRECTIONS
        .iter()
        .zip(intercepts)
        .map(|(&(oz, oy, ox, w), &count)| {
            let d_phys =
                ((ox as f64 * sx).powi(2) + (oy as f64 * sy).powi(2) + (oz as f64 * sz).powi(2))
                    .sqrt();
            count as f64 * w / d_phys
        })
        .sum();
    2.0 * vol * sum
}

/// Feret diameter: maximum physical distance between any two of `points`
/// (ITK `GetFeretDiameter` over border voxel centres). The caller passes the
/// hull candidates (`Rows::hull_candidates`), which hold the farthest pair,
/// so the O(H²) scan runs on H ≪ B points instead of ITK's O(B²) border.
fn feret_diameter(points: &[[f64; 3]]) -> f64 {
    let mut max_sq = 0.0_f64;
    for (i, a) in points.iter().enumerate() {
        for b in &points[i + 1..] {
            let dz = a[0] - b[0];
            let dy = a[1] - b[1];
            let dx = a[2] - b[2];
            let d2 = dz * dz + dy * dy + dx * dx;
            if d2 > max_sq {
                max_sq = d2;
            }
        }
    }
    max_sq.sqrt()
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Compute extended label shape statistics from a native 3-D label image.
///
/// Spacing is read from `label_image.spacing()`; shape from `label_image.shape()`.
/// Background (label 0) is excluded from results.
///
/// # Errors
///
/// Returns an error when the image buffer cannot be accessed from the host.
pub fn compute_label_shape_statistics_extended<B>(
    label_image: &Image<f32, B, 3>,
) -> anyhow::Result<Vec<LabelShapeStatisticsExtended>>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    let label_values = label_image.data_slice()?;
    let dims = label_image.shape();
    Ok(compute_label_shape_statistics_extended_from_slices(
        label_values,
        dims,
        label_image.spacing(),
    ))
}

/// Compute extended label shape statistics from pre-extracted flat slices.
///
/// `dims`:    `[Z, Y, X]` voxel dimensions (row-major: z outermost).
/// `spacing`: `[sz, sy, sx]` physical voxel size in millimetres, tensor order.
///
/// One parallel pass converts the labels to runs along x; each label is then
/// measured from its runs by [`label_shape_statistics_extended_of_runs`]'s
/// kernel, so no per-voxel index list is built.
///
/// Returns a `Vec<LabelShapeStatisticsExtended>` sorted ascending by label.
///
/// # Panics
/// Panics if `label_slice` holds a label past the grid's `Z·Y·X` voxels.
pub fn compute_label_shape_statistics_extended_from_slices(
    label_slice: &[f32],
    dims: [usize; 3],
    spacing: &Spacing<3>,
) -> Vec<LabelShapeStatisticsExtended> {
    let labels: Vec<_> = label_runs(label_slice, dims[2]).into_iter().collect();
    let spacing = spacing.to_array();
    // A label is worth a worker of its own; the default threshold of 1024 items
    // would keep almost every label image on one thread.
    moirai::map_collect_index_with::<moirai::AdaptiveWithThreshold<2>, _, _>(labels.len(), |i| {
        let (label, runs) = &labels[i];
        match Rows::new(runs.iter().cloned(), dims) {
            Ok(rows) => measure::shape_of_rows(*label, &rows, spacing),
            Err(error) => panic!("label {label}: {error}"),
        }
    })
    .into_iter()
    .flatten()
    .collect()
}
