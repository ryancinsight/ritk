//! Optical-flow force computation.

use crate::deformable_field_ops::{VectorField, VectorFieldMut};
use crate::demons::step::StepScale;

/// Compute optical-flow Thirion steps, in voxels, into caller-provided buffers.
///
/// Parallelized over z-slices; each slice writes to a disjoint
/// contiguous region in `forces`, producing no data race. Voxel forces are
/// independent (no cross-voxel reads), so z-slice granularity matches the
/// `cc_forces_into` pattern used in the SyN diffeomorphic path.
///
/// # Arguments
/// * `grad` — gradient of `fixed` per millimetre.
/// * `dims` — `[nz, ny, nx]` spatial extent; required for z-slice dispatch.
pub(crate) fn thirion_forces_into(
    fixed: &[f32],
    m_warped: &[f32],
    grad: VectorField<'_>,
    step: StepScale,
    forces: VectorFieldMut<'_>,
    dims: [usize; 3],
) {
    let [_nz, ny, nx] = dims;
    let slice_len = ny * nx;
    let VectorField {
        z: grad_z,
        y: grad_y,
        x: grad_x,
    } = grad;
    let VectorFieldMut {
        z: fz,
        y: fy,
        x: fx,
    } = forces;
    let [per_z, per_y, per_x] = step.voxels_per_mm;

    moirai::for_each_chunk_triple_mut_enumerated_with::<moirai::Adaptive, _, _, _, _>(
        fz,
        fy,
        fx,
        slice_len,
        |iz, fz_s, fy_s, fx_s| {
            let base = iz * slice_len;
            for local in 0..slice_len {
                let i = base + local;
                let diff = fixed[i] - m_warped[i];
                let gz = grad_z[i];
                let gy = grad_y[i];
                let gx = grad_x[i];
                let grad_sq = gz * gz + gy * gy + gx * gx;
                let denom = grad_sq + diff * diff / step.length_sq + step.floor;
                let scale = diff / denom;
                fz_s[local] = scale * gz * per_z;
                fy_s[local] = scale * gy * per_y;
                fx_s[local] = scale * gx * per_x;
            }
        },
    );
}
