//! Primary/secondary fused slice rendering in patient coordinates.
//!
//! This module is the single implementation for compare blending used by the
//! application shell. A fused pixel is sampled from the secondary volume only
//! after the two validated affine grids have been shown to describe parallel
//! patient-space planes in the same frame of reference.
//!
//! # Theorem (convex bounded blend)
//!
//! Let `a in [0, 1]` be the secondary blend weight and let channel values be
//! `p, s in [0, 255]`. Define `b = (1-a) * p + a * s`. Then `b in [0, 255]`.
//! The renderer uses this convex combination after each source has been
//! windowed and colour-mapped.

use crate::render::RgbaImage;
use iris::color::{ColorMap, Normalized};

use crate::dicom::pet::ClassicPetDisplay;
use crate::render::{GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;

mod errors;
mod geometry;
mod pet;
pub use pet::overlay_pet_slice;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use pet::validate_pet_pair;
mod validate;

pub use errors::FusionError;
use geometry::{nearest_secondary_voxel, slice_center_voxel, voxel_for_slice};
use validate::{
    index_tolerance, validate_axis, validate_frame_of_reference, validate_parallel_planes,
    validate_secondary_plane_coordinate, validate_selection, validate_volume,
};

/// Slice selection and display parameters for one volume in a fused render.
pub struct FusedSliceParams<'a> {
    /// Source volume with validated spatial geometry.
    pub volume: &'a LoadedVolume,
    /// Fixed voxel axis: 0 = depth, 1 = row, 2 = column.
    pub axis: usize,
    /// Fixed voxel index along [`Self::axis`].
    pub slice: usize,
    /// Window and level applied to the source values.
    pub wl: WindowLevel,
    /// Colour map applied after windowing.
    pub colormap: NamedColorMap,
}

/// Render a fused compare slice where the output geometry follows `primary`.
///
/// Primary voxel centres are transformed into patient coordinates and then
/// into the secondary continuous voxel grid. Nearest-neighbour sampling is
/// used for the secondary in-plane coordinates. A primary pixel remains
/// unchanged when its mapped secondary coordinate is outside the secondary
/// field of view. The function rejects mismatched frames and non-parallel or
/// non-coincident planes rather than presenting a normalized-coordinate blend
/// as registered anatomy.
///
/// # Errors
/// Returns [`FusionError`] when a volume, slice selection, frame of reference,
/// or physical plane relationship is invalid.
pub fn render_fused_slice(
    primary: FusedSliceParams<'_>,
    secondary: FusedSliceParams<'_>,
    secondary_alpha: f32,
) -> Result<RgbaImage, FusionError> {
    if !secondary_alpha.is_finite() {
        return Err(FusionError::InvalidBlendWeight);
    }
    let primary_transform = validate_volume(primary.volume, "primary")?;
    let secondary_transform = validate_volume(secondary.volume, "secondary")?;
    validate_selection(primary.volume, "primary", primary.axis, primary.slice)?;
    validate_selection(
        secondary.volume,
        "secondary",
        secondary.axis,
        secondary.slice,
    )?;
    validate_frame_of_reference(primary.volume, secondary.volume)?;
    validate_parallel_planes(
        &primary_transform,
        primary.axis,
        &secondary_transform,
        secondary.axis,
    )?;

    let primary_presentation =
        GrayscalePresentation::for_volume(primary.volume).map_err(|source| {
            FusionError::InvalidPresentation {
                volume: "primary",
                source,
            }
        })?;
    let secondary_presentation =
        GrayscalePresentation::for_volume(secondary.volume).map_err(|source| {
            FusionError::InvalidPresentation {
                volume: "secondary",
                source,
            }
        })?;

    let primary_center = slice_center_voxel(primary.axis, primary.slice, primary.volume.shape);
    let secondary_center =
        secondary_transform.patient_to_voxel(primary_transform.voxel_to_patient(primary_center));
    validate_secondary_plane_coordinate(
        secondary_center[secondary.axis],
        secondary.slice,
        secondary.volume.shape[secondary.axis],
    )?;

    let (primary_pixels, width, height) = primary.volume.extract_slice(primary.axis, primary.slice);
    if width == 0 || height == 0 {
        return Err(FusionError::EmptyVolume { volume: "primary" });
    }

    let alpha = secondary_alpha.clamp(0.0, 1.0);
    let inverse_alpha = 1.0 - alpha;
    let rgb_len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or(FusionError::InvalidVolumeLayout { volume: "primary" })?;
    let mut rgb = vec![0_u8; rgb_len];

    // Precompute the affine basis mapping (row, col) directly into secondary
    // voxel coordinates so the inner loop performs scalar additions instead of
    // two 3×3 affine transforms per pixel (#1767).
    let map_voxel = |row: usize, col: usize| -> [f64; 3] {
        let primary_voxel = voxel_for_slice(primary.axis, primary.slice, row, col);
        let patient = primary_transform.voxel_to_patient(primary_voxel);
        secondary_transform.patient_to_voxel(patient)
    };
    let sec_origin = map_voxel(0, 0);
    let sec_row_step = {
        let p = map_voxel(1, 0);
        [
            p[0] - sec_origin[0],
            p[1] - sec_origin[1],
            p[2] - sec_origin[2],
        ]
    };
    let sec_col_step = {
        let p = map_voxel(0, 1);
        [
            p[0] - sec_origin[0],
            p[1] - sec_origin[1],
            p[2] - sec_origin[2],
        ]
    };

    let primary_values = DisplayValueTransform::for_volume(primary.volume);
    let secondary_values = DisplayValueTransform::for_volume(secondary.volume);
    for row in 0..height {
        let row_f = row as f64;
        let row_base = [
            sec_origin[0] + row_f * sec_row_step[0],
            sec_origin[1] + row_f * sec_row_step[1],
            sec_origin[2] + row_f * sec_row_step[2],
        ];
        for col in 0..width {
            let primary_voxel = voxel_for_slice(primary.axis, primary.slice, row, col);
            let col_f = col as f64;
            let secondary_voxel = [
                row_base[0] + col_f * sec_col_step[0],
                row_base[1] + col_f * sec_col_step[1],
                row_base[2] + col_f * sec_col_step[2],
            ];
            if (secondary_voxel[secondary.axis] - secondary.slice as f64).abs()
                > index_tolerance(secondary_voxel[secondary.axis], secondary.slice as f64)
            {
                return Err(FusionError::PlaneMismatch);
            }

            let p = primary_values.apply(
                primary.volume,
                primary_voxel.map(|coordinate| coordinate as usize),
                primary_pixels[row * width + col],
            );
            let s = nearest_secondary_voxel(
                secondary.volume,
                secondary_voxel,
                secondary.axis,
                secondary.slice,
            )
            .and_then(|voxel @ [z, y, x]| {
                secondary_values.apply(secondary.volume, voxel, secondary.volume.pixel_at(z, y, x))
            });
            let p_rgb = primary
                .colormap
                .sample(Normalized::from_u8(p.map_or(0, |value| {
                    primary_presentation.apply(primary.wl, value)
                })))
                .to_rgba8();
            let s_rgb = s.map_or([0, 0, 0, 0], |value| {
                secondary
                    .colormap
                    .sample(Normalized::from_u8(
                        secondary_presentation.apply(secondary.wl, value),
                    ))
                    .to_rgba8()
            });
            let out_idx = (row * width + col) * 3;
            for channel in 0..3 {
                rgb[out_idx + channel] = if s.is_some() {
                    (inverse_alpha * f32::from(p_rgb[channel]) + alpha * f32::from(s_rgb[channel]))
                        .round() as u8
                } else {
                    p_rgb[channel]
                };
            }
        }
    }

    Ok(RgbaImage::from_rgb([width, height], &rgb))
}

/// Map the centre of a primary slice into the secondary slice index.
///
/// This helper is used by compare viewports to derive a physically matching
/// secondary plane before calling [`render_fused_slice`].
///
/// # Errors
/// Returns [`FusionError`] when either volume is malformed, frame identities
/// are not compatible, the planes are not parallel, or the primary plane lies
/// outside the secondary normal extent.
pub fn secondary_slice_for_primary(
    primary: &LoadedVolume,
    primary_axis: usize,
    primary_slice: usize,
    secondary: &LoadedVolume,
    secondary_axis: usize,
) -> Result<usize, FusionError> {
    let primary_transform = validate_volume(primary, "primary")?;
    let secondary_transform = validate_volume(secondary, "secondary")?;
    validate_selection(primary, "primary", primary_axis, primary_slice)?;
    validate_axis(secondary_axis)?;
    validate_frame_of_reference(primary, secondary)?;
    validate_parallel_planes(
        &primary_transform,
        primary_axis,
        &secondary_transform,
        secondary_axis,
    )?;

    let primary_center = slice_center_voxel(primary_axis, primary_slice, primary.shape);
    let patient = primary_transform.voxel_to_patient(primary_center);
    let secondary_voxel = secondary_transform.patient_to_voxel(patient);
    let extent = secondary.shape[secondary_axis];
    let coordinate = secondary_voxel[secondary_axis];
    if !coordinate.is_finite()
        || coordinate < -0.5
        || coordinate > extent.saturating_sub(1) as f64 + 0.5
    {
        return Err(FusionError::NoPhysicalOverlap);
    }
    let selected = coordinate.round();
    if selected < 0.0 || selected >= extent as f64 {
        return Err(FusionError::NoPhysicalOverlap);
    }
    Ok(selected as usize)
}

#[derive(Clone, Copy)]
pub(super) struct DisplayValueTransform {
    enhanced: bool,
    classic: Option<ClassicPetDisplay>,
}

impl DisplayValueTransform {
    pub(super) fn for_volume(volume: &LoadedVolume) -> Self {
        Self {
            enhanced: volume
                .metadata
                .as_ref()
                .is_some_and(|meta| meta.enhanced_pet_suv.is_some()),
            classic: ClassicPetDisplay::for_volume(volume),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn is_suv(self) -> bool {
        self.enhanced
            || self
                .classic
                .is_some_and(|classic| classic.stored_per_suv().is_some())
    }

    #[inline]
    pub(super) fn apply(self, volume: &LoadedVolume, voxel: [usize; 3], pixel: f32) -> Option<f64> {
        if self.enhanced {
            return volume.enhanced_pet_suv_at(voxel);
        }
        let raw = f64::from(pixel);
        if let Some(classic) = self.classic {
            return classic.suvbw(raw);
        }
        Some(raw)
    }
}

#[cfg(test)]
#[path = "tests_fusion.rs"]
mod tests;
