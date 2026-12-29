//! One mapping for direct fusion and an already windowed, unrotated primary frame.

use super::{
    index_tolerance, nearest_secondary_voxel, palette, slice_center_voxel,
    validate_frame_of_reference, validate_parallel_planes, validate_secondary_plane_coordinate,
    validate_selection, validate_volume, DisplayValueTransform, FusedSliceParams, FusionError,
    GrayscalePresentation, LoadedVolume,
};
use crate::render::slice_render::SourceDisplay;
use crate::{geometry::affine::AffineTransform, render::grayscale::SliceVoi};

/// Only the standalone API accepts an explicit SUVbw window for qualified
/// PET. A native source window or table must receive its own modality units.
enum SecondaryDisplay<'a> {
    Native(SourceDisplay<'a>),
    Standalone {
        values: DisplayValueTransform,
        presentation: GrayscalePresentation,
    },
}

pub(crate) struct AlignedPlane<'a> {
    primary: AffineTransform,
    secondary: AffineTransform,
    anchors: [f64; 2],
    pub(super) source: FusedSliceParams<'a>,
    minimum: u8,
    display: SecondaryDisplay<'a>,
    colors: [[u8; 4]; 256],
}

// A pair of zero anchors preserves the volume affines. Acquired
// comparisons subtract the primary slice and restore the secondary
// slice about the two local origins, in the same map for pixels and ROIs.
#[inline]
fn map(
    primary: &AffineTransform,
    secondary: &AffineTransform,
    [start, end]: [f64; 2],
    mut voxel: [f64; 3],
) -> [f64; 3] {
    voxel[0] -= start;
    let mut point = secondary.patient_to_voxel(primary.voxel_to_patient(voxel));
    point[0] += end;
    point
}

impl<'a> AlignedPlane<'a> {
    /// Public standalone rendering supplies an explicit window. A native
    /// overlay follows the mapped source plane's file window or VOI table.
    pub(crate) fn new(
        primary: &LoadedVolume,
        (axis, slice): (usize, usize),
        source: FusedSliceParams<'a>,
        voi: Option<SliceVoi<'a>>,
    ) -> Result<Self, FusionError> {
        let target = validate_volume(primary, "primary")?;
        let secondary = validate_volume(source.volume, "secondary")?;
        validate_selection(primary, "primary", axis, slice)?;
        validate_selection(source.volume, "secondary", source.axis, source.slice)?;
        validate_frame_of_reference(primary, source.volume)?;
        validate_parallel_planes(&target, axis, &secondary, source.axis)?;
        let (target, secondary, anchors) = if voi.is_some()
            && axis == 0
            && source.axis == 0
            && super::acquired::measured(primary, source.volume)
        {
            // Native DICOM depth indices fit in u32, exactly representable in binary64.
            (
                super::acquired::local(primary, &target, slice, "primary")?,
                super::acquired::local(source.volume, &secondary, source.slice, "secondary")?,
                [slice as f64, source.slice as f64],
            )
        } else {
            (target, secondary, [0.; 2])
        };
        let center = slice_center_voxel(axis, slice, primary.shape);
        let mapped = map(&target, &secondary, anchors, center);
        validate_secondary_plane_coordinate(
            mapped[source.axis],
            source.slice,
            source.volume.shape[source.axis],
        )?;
        let presentation = GrayscalePresentation::for_volume(source.volume).map_err(|source| {
            FusionError::InvalidPresentation {
                volume: "secondary",
                source,
            }
        })?;
        let display = match voi {
            Some(voi) => SecondaryDisplay::Native(SourceDisplay::new(
                source.volume,
                presentation.for_plane(source.volume, source.axis, source.slice),
                voi,
            )),
            None => SecondaryDisplay::Standalone {
                values: DisplayValueTransform::for_volume(source.volume),
                presentation,
            },
        };
        Ok(Self {
            primary: target,
            secondary,
            anchors,
            minimum: 0,
            display,
            colors: palette(source.colormap),
            source,
        })
    }

    // A near-parallel plane can drift at the edges, so verify coincidence
    // at each sample, beyond the shared center check.
    pub(super) fn mapped_voxel(&self, voxel: [f64; 3]) -> Result<Option<[usize; 3]>, FusionError> {
        let point = map(&self.primary, &self.secondary, self.anchors, voxel);
        let source = &self.source;
        let depth = point[source.axis];
        if !depth.is_finite()
            || (depth - source.slice as f64).abs() > index_tolerance(depth, source.slice as f64)
        {
            return Err(FusionError::PlaneMismatch);
        }
        Ok(nearest_secondary_voxel(
            source.volume,
            point,
            source.axis,
            source.slice,
        ))
    }

    fn sample(&self, voxel: [f64; 3]) -> Result<Option<u8>, FusionError> {
        let source = &self.source;
        let Some(sample @ [z, y, x]) = self.mapped_voxel(voxel)? else {
            return Ok(None);
        };
        let value = source.volume.pixel_at(z, y, x);
        Ok(match &self.display {
            SecondaryDisplay::Native(display) => display.intensity(sample, value),
            SecondaryDisplay::Standalone {
                values,
                presentation,
            } => values
                .apply(source.volume, sample, value)
                .map(|v| presentation.apply(source.wl, v)),
        })
    }

    pub(crate) fn blend(
        &self,
        voxel: [f64; 3],
        alpha: f32,
        rgb: &mut [u8],
    ) -> Result<bool, FusionError> {
        let Some(byte) = self.sample(voxel)? else {
            return Ok(false);
        };
        // A threshold hides the color but does not remove geometric
        // coverage. Even a fully suppressed plane still shows the primary.
        if byte < self.minimum {
            return Ok(true);
        }
        let color = self.colors[usize::from(byte)];
        for (p, s) in rgb[..3].iter_mut().zip(color) {
            *p = ((1.0 - alpha) * f32::from(*p) + alpha * f32::from(s)).round() as u8;
        }
        Ok(true)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AlignedPlane<'_> {
    pub(crate) fn secondary_index(&self) -> usize {
        self.source.slice
    }

    pub(crate) fn with_threshold(mut self, minimum: u8) -> Self {
        self.minimum = minimum;
        self
    }

    pub(crate) fn intersects(
        &self,
        primary: &LoadedVolume,
        axis: usize,
        slice: usize,
    ) -> Result<bool, FusionError> {
        let (width, height) = primary.slice_dimensions(axis);
        // Affine depth attains its extrema at corners. Reject drift there
        // before stopping the coverage search at the first valid sample.
        for row in [0, height - 1] {
            for col in [0, width - 1] {
                self.sample(super::voxel_for_slice(axis, slice, row, col))?;
            }
        }
        for row in 0..height {
            for col in 0..width {
                if self
                    .sample(super::voxel_for_slice(axis, slice, row, col))?
                    .is_some()
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(crate) fn paint(
        &self,
        primary: &LoadedVolume,
        axis: usize,
        slice: usize,
        alpha: f32,
        image: &mut [u8],
    ) -> Result<bool, FusionError> {
        let (width, height) = primary.slice_dimensions(axis);
        if (width * height).checked_mul(4) != Some(image.len()) {
            return Err(FusionError::InvalidOverlaySize);
        }
        let mut covered = false;
        for (i, pixel) in image.chunks_exact_mut(4).enumerate() {
            let voxel = super::voxel_for_slice(axis, slice, i / width, i % width);
            covered |= self.blend(voxel, alpha, pixel)?;
        }
        Ok(covered)
    }
}
