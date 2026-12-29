//! The third panel owns a secondary display source. Its primary app supplies
//! slice, VOI, inversion, orientation and navigation exactly as in a source pane.

mod adjust;
mod opacity;
mod regions;
pub(crate) use adjust::{Adjustment, WindowChange};
pub(crate) use opacity::Opacity;
pub(crate) use regions::PetRegions;

use super::{Comparison, LoadedVolume, Overlays, PresentationFrame, SnapApp, WindowLevel};
use crate::render::{
    fusion::AlignedPlane, grayscale::SliceVoi, secondary_slice_for_primary, FusedSliceParams,
    FusionError, NamedColorMap,
};
use anyhow::{ensure, Context, Result};
use std::sync::{Arc, Weak};

pub(super) struct Fusion {
    primary: Weak<Vec<f32>>,
    // Zero-based catalog rows identify acquisitions independently of the
    // current positions of their panels. Appending studies preserves rows.
    rows: [usize; 2],
    secondary: LoadedVolume,
    tables: Vec<Option<Arc<ritk_io::VoiLut>>>,
    window: WindowLevel,
    colormap: NamedColorMap,
    opacity: Opacity,
    minimum: u8,
    manual: Option<WindowLevel>,
}

fn reference(volume: &LoadedVolume) -> Result<(&str, &str)> {
    // A concatenation member can contain frames from several phases.
    // Its top-level position cannot qualify the selected reconstruction.
    ensure!(
        !volume.metadata.as_deref().is_some_and(|m| m.enhanced_pet_selection.is_some()),
        "Use the source pane to inspect Enhanced PET phases. Comparison requires independently qualified stacks."
    );
    ensure!(
        matches!(volume.measurement_spacing(), Some((_, Some(_)))),
        "Fusion requires source-qualified DICOM patient geometry"
    );
    volume
        .metadata
        .as_deref()
        .and_then(|m| m.common_spatial_reference())
        .context("Fusion requires one explicit study and frame of reference per series")
}

impl SnapApp {
    /// A change of grid must never move or silently discard a measurement.
    pub(crate) fn can_replace_fusion(&self) -> bool {
        self.annotations.is_empty()
            && self.label_editor.is_none()
            && self.length_calibrations.is_empty()
            && self.tool_state.is_idle()
            && self.custom_presets.iter().all(Option::is_none)
    }

    pub(crate) fn prepare_comparison(
        &mut self,
        source: &Self,
        other: &Self,
        rows: [usize; 2],
    ) -> Result<()> {
        self.load_comparison_grid(source)?;
        self.axis = source.axis;
        self.set_displayed_plane(source.axis, source.displayed_plane(source.axis));
        let primary = self.loaded.as_ref().context("missing primary series")?;
        let secondary = other.loaded.as_ref().context("missing comparison series")?;
        ensure!(
            reference(primary)? == reference(secondary)?,
            "study or frame of reference identifiers differ"
        );
        let fusion = Fusion {
            primary: Arc::downgrade(&primary.data),
            rows,
            secondary: secondary.clone(),
            tables: other.voi_tables.clone(),
            window: Self::opening_display(secondary).1.window_level(),
            colormap: other.colormap,
            opacity: Opacity::default(),
            minimum: 0,
            manual: None,
        };
        // Admission must fail before installing a panel. Later the user can
        // scroll beyond the overlap and back without losing either source.
        let slice = self.displayed_plane(self.axis);
        let plane = fusion.plane(primary, self.axis, slice)?;
        ensure!(
            plane.intersects(primary, self.axis, slice)?,
            "no overlapping samples on the selected plane"
        );
        self.overlays.fusion = Some(Box::new(fusion));
        Ok(())
    }
}

impl Fusion {
    fn plane(
        &self,
        primary: &LoadedVolume,
        axis: usize,
        slice: usize,
    ) -> Result<AlignedPlane<'_>, FusionError> {
        let volume = &self.secondary;
        let index = secondary_slice_for_primary(primary, axis, slice, volume, axis)?;
        let wl = self.window_for_plane(axis, index);
        let table = (axis == 0 && self.manual.is_none())
            .then(|| self.tables.get(index)?.as_deref())
            .flatten();
        AlignedPlane::new(
            primary,
            (axis, slice),
            FusedSliceParams {
                volume,
                axis,
                slice: index,
                wl,
                colormap: self.colormap,
            },
            Some(table.map_or(SliceVoi::Window(wl), SliceVoi::Table)),
        )
    }
}

impl Overlays {
    pub(crate) fn cycle_fusion(&mut self) -> Option<&'static str> {
        let fusion = self.fusion.as_mut()?;
        fusion.opacity = fusion.opacity.next();
        Some(fusion.opacity.label())
    }

    pub(crate) fn fusion_rows(&self) -> Option<[usize; 2]> {
        self.fusion.as_ref().map(|fusion| fusion.rows)
    }

    pub(crate) fn has_fusion(&self) -> bool {
        self.fusion.is_some()
    }

    pub(crate) fn paint_comparison(
        &self,
        primary: &LoadedVolume,
        axis: usize,
        slice: usize,
        frame: &mut PresentationFrame,
    ) -> Result<Comparison> {
        let Some(fusion) = &self.fusion else {
            return Ok(Comparison::Source);
        };
        if fusion.primary.ptr_eq(&Arc::downgrade(&primary.data)) {
            match fusion.plane(primary, axis, slice).and_then(|plane| {
                plane.with_threshold(fusion.minimum).paint(
                    primary,
                    axis,
                    slice,
                    fusion.opacity.alpha(),
                    frame.rgba_mut(),
                )
            }) {
                Ok(true) => return Ok(Comparison::Matched(fusion.opacity)),
                Ok(false)
                | Err(
                    FusionError::NoPhysicalOverlap
                    | FusionError::PlaneMismatch
                    | FusionError::NonParallelPlanes,
                ) => {}
                Err(error) => return Err(error.into()),
            }
        }
        // Never leave a partial blend or the previous slice visible when the
        // user scrolls to an unsupported plane or changes the primary grid.
        for pixel in frame.rgba_mut().chunks_exact_mut(4) {
            pixel.copy_from_slice(&[0, 0, 0, 255]);
        }
        Ok(Comparison::Unavailable)
    }
}
