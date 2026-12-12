//! Multi-resolution control grid refinement via B-spline subdivision.
//!
//! Implements the cubic B-spline subdivision rule (1D) on the dyadic grid
//! `Q`:
//!
//! ```text
//! Q[2i]     = (P[i-1] + 6·P[i] + P[i+1]) / 8      (vertex rule)
//! Q[2i + 1] = (P[i] + P[i+1]) / 2                 (edge rule)
//! ```
//!
//! The evaluator places coarse node `i` at voxel `(i − 1)·h` and fine node `j`
//! at `(j − 1)·h/2`, so coarse node `i` coincides with fine node `2i − 1`. The
//! refined lattice is therefore `new[j] = Q[j + 1]`, `j ∈ [0, 2n − 2)`; storing
//! `Q` itself shifted the field by `+h/2` voxels per level (#1187).
//!
//! Applied as three sequential separable 1D passes to refine a 3D control lattice.

use crate::deformable_field_ops::flat;

/// Refined control grid: `(disp_z, disp_y, disp_x, new_dims, new_spacing)`.
type RefinedControlGrid = (Vec<f32>, Vec<f32>, Vec<f32>, [usize; 3], [f64; 3]);

/// Double the control-grid resolution via B-spline subdivision.
///
/// Each control-point displacement is subdivided using the cubic B-spline
/// refinement mask so that the represented displacement field is preserved
/// exactly (to within floating-point precision). The control spacing is halved.
pub(super) fn refine_control_grid(
    cp_z: &[f32],
    cp_y: &[f32],
    cp_x: &[f32],
    ctrl_dims: &[usize; 3],
    ctrl_spacing: &[f64; 3],
) -> RefinedControlGrid {
    let [cnz, cny, cnx] = *ctrl_dims;

    let new_spacing = [
        ctrl_spacing[0] / 2.0,
        ctrl_spacing[1] / 2.0,
        ctrl_spacing[2] / 2.0,
    ];

    // Fine node j sits at voxel (j − 1)·h/2; dropping the dyadic node Q[0]
    // (which lies outside the coarse support) keeps 2n − 2 nodes, which still
    // cover the image: ceil(N/h) + 3 coarse nodes give 2·ceil(N/h) + 4 fine
    // nodes, and the fine evaluator needs floor(2(N − 1)/h) + 4.
    let new_dims = [refined_len(cnz), refined_len(cny), refined_len(cnx)];
    let [nnz, nny, nnx] = new_dims;
    let nn = nnz * nny * nnx;

    let mut new_z = vec![0.0_f32; nn];
    let mut new_y = vec![0.0_f32; nn];
    let mut new_x = vec![0.0_f32; nn];

    for comp_pair in [(cp_z, &mut new_z), (cp_y, &mut new_y), (cp_x, &mut new_x)] {
        let (old, new) = comp_pair;
        refine_component(old, new, [cnz, cny, cnx], [nnz, nny, nnx]);
    }

    (new_z, new_y, new_x, new_dims, new_spacing)
}

/// Number of fine nodes produced from `n` coarse nodes along one axis.
#[inline]
fn refined_len(n: usize) -> usize {
    if n > 1 {
        2 * n - 2
    } else {
        n
    }
}

/// Fine-node value `new[j] = Q[j + 1]` of the dyadic subdivision of the
/// `n` coarse values read through `p` (indices clamped at both ends).
#[inline]
fn subdivide_at(p: impl Fn(usize) -> f32, n: usize, j: usize) -> f32 {
    if n == 1 {
        return p(0);
    }
    let q = j + 1;
    let i = q / 2;
    let p0 = p(i.min(n - 1));
    let pp = p((i + 1).min(n - 1));
    if q.is_multiple_of(2) {
        let pm = p(i.saturating_sub(1));
        (pm + 6.0 * p0 + pp) / 8.0
    } else {
        (p0 + pp) / 2.0
    }
}

/// Apply 3D B-spline subdivision to a single displacement component via three
/// sequential separable 1D passes.
fn refine_component(old: &[f32], new: &mut [f32], old_dims: [usize; 3], new_dims: [usize; 3]) {
    let [oz, oy, ox] = old_dims;
    let [nz, ny, nx] = new_dims;

    // Pass 1: subdivide along X.  old [oz, oy, ox] -> tmp1 [oz, oy, nx]
    let mut tmp1 = vec![0.0_f32; oz * oy * nx];
    for iz in 0..oz {
        for iy in 0..oy {
            for jx in 0..nx {
                tmp1[iz * oy * nx + iy * nx + jx] =
                    subdivide_at(|ix| old[flat(iz, iy, ix, oy, ox)], ox, jx);
            }
        }
    }

    // Pass 2: subdivide along Y.  tmp1 [oz, oy, nx] -> tmp2 [oz, ny, nx]
    let mut tmp2 = vec![0.0_f32; oz * ny * nx];
    for iz in 0..oz {
        for jy in 0..ny {
            for jx in 0..nx {
                tmp2[iz * ny * nx + jy * nx + jx] =
                    subdivide_at(|iy| tmp1[iz * oy * nx + iy * nx + jx], oy, jy);
            }
        }
    }

    // Pass 3: subdivide along Z.  tmp2 [oz, ny, nx] -> new [nz, ny, nx]
    for jz in 0..nz {
        for jy in 0..ny {
            for jx in 0..nx {
                new[jz * ny * nx + jy * nx + jx] =
                    subdivide_at(|iz| tmp2[iz * ny * nx + jy * nx + jx], oz, jz);
            }
        }
    }
}
