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
//!   I\[r,c\] = (1/N) Σ_{V_k} p\[r\]·p\[c\]
//!
//! **Principal moments** λ_0 ≤ λ_1 ≤ λ_2: eigenvalues of I, computed via the
//! Cardano / characteristic-polynomial method (Kopp 2008, Eberly 2021 §2).
//!
//! **Elongation** = √(λ_2/λ_1) ∈ \[1, ∞) (ITK convention); 1.0 when λ_1 ≤ 0.
//! **Flatness**   = √(λ_1/λ_0) ∈ \[1, ∞) (ITK convention); 1.0 when λ_0 ≤ 0.
//!
//! **Feret diameter** (ITK `GetFeretDiameter`): maximum Euclidean distance in
//! physical units between any two surface voxels of the region.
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
//! moments in closed form (O(R)), Crofton intercepts and the 6-connected
//! boundary by interval overlap with neighbouring rows (O(R·log R)), and the
//! Feret scan over the boundary set (O(B²), B ≪ N). Labels run in parallel.
//! No per-voxel index list or dense grid is built, so a label map's objects
//! are measured from their lines directly.

use aequitas::systems::si::quantities::{Area, Length};
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::Image;
use ritk_spatial::{Point, Spacing};

use std::f64::consts::PI;

use crate::runs::label_runs;

mod measure;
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
    /// `ShapeLabelObject::GetFlatness`). ∈ \[1, ∞); 1.0 = isotropic.
    pub flatness: f64,
    /// √(λ_2/λ_1): largest/second-largest principal moment ratio (ITK
    /// `ShapeLabelObject::GetElongation`). ∈ \[1, ∞); 1.0 = isotropic.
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
    /// (length²).
    pub principal_moments: [Area; 3],
    /// Centroid in voxel coordinates.
    pub centroid: Point<3>,
}

// ── Private helpers ───────────────────────────────────────────────────────────

/// Singularity epsilon for the Cardano eigenvalue solver: when the off-diagonal
/// norm `p` falls below this threshold the inertia tensor is essentially a scalar
/// multiple of the identity and all three eigenvalues equal the mean diagonal `qÌ„`.
const EIGENVALUE_SINGULARITY_EPS: f64 = 1e-12;

/// Eigenvalues of a 3×3 real symmetric matrix via Cardano's formula.
///
/// # Formula
/// With q̄ = tr(M)/3,  p1 = Σ off-diagonal²,  p2 = Σ(M_ii−q̄)² + 2p1:
///   p = √(p2/6),  B = (M − q̄I)/p  (entries in [−2,2] when p > 0),
///   r = clamp(det(B)/2, −1, 1),  φ = arccos(r)/3.
/// Eigenvalues: q̄ + 2p·cos(φ + 2kπ/3) for k = 0,1,2.
/// Degenerate (p ≈ 0): all eigenvalues = q̄.
/// Returns values sorted ascending.
#[inline]
pub(crate) fn sym3_eigenvalues(
    m00: f64,
    m11: f64,
    m22: f64,
    m01: f64,
    m02: f64,
    m12: f64,
) -> [f64; 3] {
    let q = (m00 + m11 + m22) / 3.0;
    let p1 = m01 * m01 + m02 * m02 + m12 * m12;
    let p2 = (m00 - q) * (m00 - q) + (m11 - q) * (m11 - q) + (m22 - q) * (m22 - q) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();

    // Degenerate / spherical case: matrix is a scalar multiple of identity.
    if p < EIGENVALUE_SINGULARITY_EPS {
        return [q, q, q];
    }

    // Scaled matrix B = (M − q·I) / p; guaranteed det(B) ∈ [−2, 2].
    let b00 = (m00 - q) / p;
    let b11 = (m11 - q) / p;
    let b22 = (m22 - q) / p;
    let b01 = m01 / p;
    let b02 = m02 / p;
    let b12 = m12 / p;

    let det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);

    let r = (det_b / 2.0).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    let eig0 = q + 2.0 * p * phi.cos();
    let eig1 = q + 2.0 * p * (phi + 2.0 * PI / 3.0).cos();
    // Use the third cosine term instead of the trace invariant (3q − eig0 − eig1)
    // to avoid catastrophic cancellation when two eigenvalues are near-equal or zero.
    let eig2 = q + 2.0 * p * (phi + 4.0 * PI / 3.0).cos();

    let mut eigs = [eig0, eig1, eig2];
    eigs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    eigs
}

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

/// Feret diameter: maximum physical distance between any two surface voxels
/// (ITK `GetFeretDiameter`). Interior voxels can never be the farthest pair, so
/// the search is restricted to the 6-connected boundary set (size B ≪ N); the
/// pairwise scan is O(B²), matching ITK's own complexity.
fn feret_from_boundary(boundary_phys: &[[f64; 3]]) -> f64 {
    let mut max_sq = 0.0_f64;
    for (i, a) in boundary_phys.iter().enumerate() {
        for b in &boundary_phys[i + 1..] {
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
pub fn compute_label_shape_statistics_extended_from_slices(
    label_slice: &[f32],
    dims: [usize; 3],
    spacing: &Spacing<3>,
) -> Vec<LabelShapeStatisticsExtended> {
    let labels: Vec<_> = label_runs(label_slice, dims[2]).into_iter().collect();
    let spacing = spacing.to_array();
    moirai::map_collect_index_with::<moirai::Adaptive, _, _>(labels.len(), |i| {
        let (label, runs) = &labels[i];
        measure::shape_of_rows(*label, &Rows::new(runs.iter().cloned(), dims), spacing)
    })
    .into_iter()
    .flatten()
    .collect()
}
