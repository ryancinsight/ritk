//! RT Dose Grid slice projection for viewport overlay rendering.
//!
//! Projects an [`RtDoseGrid`] onto a volume MPR slice by mapping each volume
//! voxel to patient space and then into dose grid coordinates via the inverse
//! dose affine transform.
//!
//! # Coordinate systems
//!
//! DICOM ImageOrientationPatient stores two direction cosines:
//! - `F[0..3]` = row direction (direction of increasing column index)
//! - `F[3..6]` = column direction (direction of increasing row index)
//!
//! The dose grid patient-space affine for voxel `(frame, row, col)`:
//! ```text
//! P = origin + col * col_spacing * F[0..3]
//!            + row * row_spacing * F[3..6]
//!            + frame_offset[frame] * normal_dir
//! ```
//! where `normal_dir = F[0..3] × F[3..6]` (unit vector).
//!
//! # Algorithm
//!
//! For each pixel `(row, col)` of the volume slice at `axis/slice_index`:
//! 1. Compute the patient-space position using the volume's `origin`, `direction`,
//!    and `spacing`: `P = origin + D · (spacing ⊙ [d, r, c])`, where `D` is the
//!    row-major direction matrix with tensor-order columns.
//! 2. Map the patient-space position into dose grid voxel coordinates using the
//!    inverse of the dose affine (nearest-neighbor lookup).
//! 3. If the voxel falls within the dose grid extents, read the dose in Gy.
//! 4. Return `f32::NAN` for voxels outside the dose grid.
//!
//! # Result layout
//!
//! The returned `Vec<f32>` is flat row-major with length `slice_rows * slice_cols`.
//! Values are dose in Gy (signed for ERROR grids) or `f32::NAN` (outside dose extent).

use super::rt_dose_analytics::VolumeGeometry;
use crate::geometry::length_mm;
use ritk_io::RtDoseGrid;

/// Project a dose grid onto one MPR slice of the reference volume.
///
/// Returns a row-major flat dose map (`slice_rows × slice_cols`) with values in
/// Gy (signed for ERROR grids) or `f32::NAN` for voxels outside the dose grid spatial extent.
///
/// # Arguments
/// - `rt_dose` — the loaded RT Dose grid.
/// - `axis` — MPR axis: 0 = axial, 1 = coronal, 2 = sagittal.
/// - `slice_index` — slice index along `axis`.
/// - `vol` supplies patient-space origin, tensor-order spacing and direction.
///
/// Returns `None` when projection geometry is unavailable.
pub fn extract_dose_slice_for_volume(
    rt_dose: &RtDoseGrid,
    axis: usize,
    slice_index: usize,
    vol: VolumeGeometry,
) -> Option<Vec<f32>> {
    project_dose(rt_dose, axis, slice_index, vol, |dose| dose as f32)
}

/// Preserve decoded precision for analysis. Only the display adapter narrows to f32.
pub(super) fn project_dose<T: Copy>(
    rt_dose: &RtDoseGrid,
    axis: usize,
    slice_index: usize,
    vol: VolumeGeometry,
    convert: impl Fn(f64) -> T,
) -> Option<Vec<T>> {
    let vol_shape = vol.shape;
    let vol_direction = vol.direction;
    let vol_origin = vol
        .origin
        .map(|x| gaia_cartesian::WorldPosition::from_base(x.into_base()));
    let vol_spacing = vol.spacing.map(length_mm);
    if vol_shape.contains(&0)
        || vol_spacing.iter().any(|&s| !s.is_finite() || s <= 0.)
        || rt_dose.frame_offsets.iter().any(|f| !f.is_finite())
    {
        return None;
    }
    let direction = core::array::from_fn(|i| core::array::from_fn(|j| vol_direction[3 * i + j]));
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    let dose_origin = rt_dose.image_position?.map(|mm| {
        let position = Length::from_unit::<Millimeter>(mm);
        gaia_cartesian::WorldPosition::from_base(position.into_base())
    });
    let grid_spacing = vol
        .spacing
        .map(|x| gaia_cartesian::AxisSpacing::from_base(x.into_base()));
    let mm_step =
        gaia_cartesian::AxisSpacing::from_base(Length::from_unit::<Millimeter>(1.0).into_base());
    let dose_orient = rt_dose.image_orientation?;
    let dose_spacing = rt_dose.pixel_spacing?;

    // Dose grid column direction (DICOM F[0..3]).
    let dc = [dose_orient[0], dose_orient[1], dose_orient[2]];
    // Dose grid row direction (DICOM F[3..6]).
    let dr = [dose_orient[3], dose_orient[4], dose_orient[5]];
    // Dose grid normal = dc × dr (unit vector).
    let dn = cross3(dc, dr);

    // Dose affine columns (physical mm per unit dose-grid step).
    let step_col = [
        dc[0] * dose_spacing[1],
        dc[1] * dose_spacing[1],
        dc[2] * dose_spacing[1],
    ];
    let step_row = [
        dr[0] * dose_spacing[0],
        dr[1] * dose_spacing[0],
        dr[2] * dose_spacing[0],
    ];

    // Slice output dimensions based on axis.
    let [vol_depth, vol_rows, vol_cols] = vol_shape;
    let (slice_rows, slice_cols, fixed_idx) = match axis {
        0 => (
            vol_rows,
            vol_cols,
            slice_index.min(vol_depth.saturating_sub(1)),
        ),
        1 => (
            vol_depth,
            vol_cols,
            slice_index.min(vol_rows.saturating_sub(1)),
        ),
        _ => (
            vol_depth,
            vol_rows,
            slice_index.min(vol_cols.saturating_sub(1)),
        ),
    };

    let dose_depth = rt_dose.n_frames;
    let dose_rows = rt_dose.rows;
    let dose_cols = rt_dose.cols;

    // Build precomputed frame offset → normal direction mm table.
    // For each frame f, the z-displacement from dose_origin is frame_offsets[f].
    // Dose voxel patient position:
    //   P = dose_origin + col*step_col + row*step_row + frame_offsets[f]*dn
    // Inverse: given patient point P, solve for (frame, row, col).
    //
    // Build 3×3 inverse of [step_col | step_row | dn*1mm] using Gaia.
    // Columns of A: [step_col, step_row, dn].
    let a = [
        step_col[0],
        step_row[0],
        dn[0],
        step_col[1],
        step_row[1],
        dn[1],
        step_col[2],
        step_row[2],
        dn[2],
    ];
    let inv_a = gaia_cartesian::invert_direction(
        core::array::from_fn(|i| core::array::from_fn(|j| a[3 * i + j])),
        1e-12,
    )?;

    let mut dose_map = vec![convert(f64::NAN); slice_rows.checked_mul(slice_cols)?];

    for sr in 0..slice_rows {
        for sc in 0..slice_cols {
            // Compute volume voxel coordinates (vd, vr, vc) for this pixel.
            let (vd, vr, vc): (usize, usize, usize) = match axis {
                0 => (fixed_idx, sr, sc),
                1 => (sr, fixed_idx, sc),
                _ => (sr, sc, fixed_idx),
            };

            // Volume voxel → patient space. `vol_direction` is the row-major
            // readout of the RITK direction matrix whose columns are in
            // tensor order [depth, row, col], so
            //   P_i = origin_i + Σ_j direction[3i + j] · spacing_j · v_j
            // with v = [vd, vr, vc] (the same contract as
            // `geometry::affine::AffineTransform::from_parts`, #1235).
            let patient = gaia_cartesian::index_to_world(
                [vd as f64, vr as f64, vc as f64],
                vol_origin,
                grid_spacing,
                &direction,
            );
            let [dose_col_f, dose_row_f, dose_z_mm] =
                gaia_cartesian::world_to_index(patient, dose_origin, [mm_step; 3], &inv_a);
            if ![dose_col_f, dose_row_f, dose_z_mm]
                .iter()
                .all(|x| x.is_finite())
            {
                return None;
            }

            // Nearest-neighbor in the dose column and row dimensions.
            let dose_col = dose_col_f.round() as isize;
            let dose_row = dose_row_f.round() as isize;
            if dose_col < 0
                || dose_row < 0
                || dose_col >= dose_cols as isize
                || dose_row >= dose_rows as isize
            {
                continue;
            }
            let dose_col = dose_col as usize;
            let dose_row = dose_row as usize;

            // Find closest dose frame by matching frame_offsets[f] ≈ dose_z_mm.
            let closest_frame = rt_dose
                .frame_offsets
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - dose_z_mm)
                        .abs()
                        .partial_cmp(&(*b - dose_z_mm).abs())
                        .expect("infallible: validated precondition")
                })
                .map(|(i, _)| i)?;

            // Require the nearest frame to be within half the slice spacing.
            let frame_spacing = if rt_dose.frame_offsets.len() >= 2 {
                (rt_dose.frame_offsets[1] - rt_dose.frame_offsets[0]).abs()
            } else {
                1.0
            };
            let nearest_offset = rt_dose.frame_offsets[closest_frame];
            if (nearest_offset - dose_z_mm).abs() > frame_spacing * 0.5 + 1e-3 {
                continue;
            }

            if closest_frame >= dose_depth {
                continue;
            }

            let idx = closest_frame * dose_rows * dose_cols + dose_row * dose_cols + dose_col;
            if idx < rt_dose.dose_gy.len() {
                dose_map[sr * slice_cols + sc] = convert(rt_dose.dose_gy[idx]);
            }
        }
    }

    Some(dose_map)
}

/// Map a dose value (Gy) to an RGBA color using a hot colormap.
///
/// Dose is mapped linearly from `[min_dose, max_dose]` onto the spectrum:
/// - 0%: transparent (alpha=0)
/// - 10–30%: blue
/// - 30–60%: green
/// - 60–85%: yellow
/// - 85–100%: red/white
///
/// Returns `[r, g, b, a]` where `a = 0` for zero-dose voxels or NaN.
pub fn dose_to_rgba(dose_gy: f32, min_dose: f32, max_dose: f32, opacity: f32) -> [u8; 4] {
    if dose_gy.is_nan() || dose_gy <= 0.0 || max_dose <= min_dose {
        return [0, 0, 0, 0];
    }
    let t = ((dose_gy - min_dose) / (max_dose - min_dose)).clamp(0.0, 1.0);
    // Thresholds are dose isodose line boundaries (5 segments).
    let (r, g, b) = if t < 0.2 {
        // 0..20%: blue (dark → bright blue)
        let s = t / 0.2;
        (0.0_f32, 0.0, 0.4 + 0.6 * s)
    } else if t < 0.4 {
        // 20..40%: cyan
        let s = (t - 0.2) / 0.2;
        (0.0, s, 1.0)
    } else if t < 0.6 {
        // 40..60%: green
        let s = (t - 0.4) / 0.2;
        (0.0, 1.0, 1.0 - s)
    } else if t < 0.8 {
        // 60..80%: yellow
        let s = (t - 0.6) / 0.2;
        (s, 1.0, 0.0)
    } else {
        // 80..100%: red
        let s = (t - 0.8) / 0.2;
        (1.0, 1.0 - s, 0.0)
    };
    let alpha = (opacity.clamp(0.0, 1.0) * 200.0) as u8; // semi-transparent
    [
        (r * 255.0) as u8,
        (g * 255.0) as u8,
        (b * 255.0) as u8,
        alpha,
    ]
}

// ── Internal geometry helpers ─────────────────────────────────────────────────

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests;
