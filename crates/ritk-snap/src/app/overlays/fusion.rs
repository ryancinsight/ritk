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
    let metadata = volume
        .metadata
        .as_deref()
        .context("Fusion requires DICOM metadata")?;
    if let Some(selection) = &metadata.enhanced_pet_selection {
        let (study, series, frame) = selection.selected_spatial_reference().context(
            "Enhanced PET requires patient geometry and identifiers from the selected frames",
        )?;
        let selected = &selection.volumes()[selection.selected_index()];
        let calibration = match (&metadata.enhanced_pet_suv, &selected.suv_bw) {
            (Some(loaded), Some(expected)) => loaded.shares_samples_with(expected),
            (None, None) => true,
            _ => false,
        };
        ensure!(
            volume.modality.as_deref() == Some("PT")
                && metadata.modality.as_deref() == Some("PT")
                && metadata.study_instance_uid.as_deref() == Some(study)
                && metadata.series_instance_uid.as_deref() == Some(series)
                && metadata.frame_of_reference_uid.as_deref() == Some(frame)
                && metadata.common_spatial_reference() == Some((study, frame))
                && matches!(volume.measurement_spacing(), Some((_, Some(_))))
                && &volume.padding == selection.selected_padding()
                && calibration,
            "Enhanced PET selection does not match the displayed frames"
        );
        return Ok((study, frame));
    }
    ensure!(
        !metadata
            .slices
            .iter()
            .any(|s| s.sop_class_uid.as_deref() == Some("1.2.840.10008.5.1.4.1.1.130")),
        "Enhanced PET requires a selected reconstruction"
    );
    ensure!(
        matches!(volume.measurement_spacing(), Some((_, Some(_)))),
        "Fusion requires source-qualified DICOM patient geometry"
    );
    metadata
        .common_spatial_reference()
        .context("Fusion requires one explicit study and frame of reference per series")
}

impl SnapApp {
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
        crate::render::fusion::identity::check_patient_pair(primary, secondary)?;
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

    pub(crate) fn overlay_pet_selection(&self) -> Option<&ritk_io::EnhancedPetSelection> {
        self.fusion
            .as_ref()?
            .secondary
            .metadata
            .as_deref()?
            .enhanced_pet_selection
            .as_ref()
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
