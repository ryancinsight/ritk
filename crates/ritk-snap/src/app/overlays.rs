//! Patient-space overlays belong to one panel and are discarded on volume replacement.
use super::SnapApp;
use crate::{
    dicom::{loader::load_volume_from_path, pet::ClassicPetDisplay},
    presentation::PresentationFrame,
    render::{overlay_pet_slice, WindowLevel},
    tracts::TractOverlay,
    LoadedVolume,
};
use anyhow::{ensure, Context, Result};
use std::path::Path;

#[derive(Default)]
pub(crate) struct Overlays {
    pet: Option<Box<Pet>>,
    tracts: Option<TractOverlay>,
}
struct Pet {
    volume: LoadedVolume,
    window: WindowLevel,
    units: &'static str,
    alpha: f32,
}

impl Overlays {
    pub(crate) fn paint(
        &self,
        primary: &LoadedVolume,
        axis: usize,
        slice: usize,
        frame: &mut PresentationFrame,
    ) -> Result<()> {
        if let Some(p) = &self.pet {
            overlay_pet_slice(
                frame.rgba_mut(),
                primary,
                axis,
                slice,
                &p.volume,
                p.window,
                p.alpha,
            )?;
        }
        if let Some(t) = &self.tracts {
            let width = frame.width() as usize;
            t.paint(frame.rgba_mut(), width, axis, slice);
        }
        Ok(())
    }

    pub(crate) fn label(&self) -> Option<&'static str> {
        match (&self.pet, &self.tracts) {
            (Some(_), Some(_)) => Some("PET + tracts"),
            (Some(p), None) => Some(p.units),
            (None, Some(_)) => Some("Tracts"),
            _ => None,
        }
    }
    pub(crate) fn cycle_alpha(&mut self) -> Result<String> {
        let pet = self.pet.as_mut().context("Load a PET overlay first")?;
        pet.alpha = if pet.alpha >= 0.75 {
            0.25
        } else {
            pet.alpha + 0.25
        };
        Ok(format!("{} · {:.0}% opacity", pet.units, pet.alpha * 100.))
    }
}

impl SnapApp {
    pub(crate) fn attach_tracts(&mut self, path: &Path) -> Result<String> {
        let volume = self
            .loaded
            .as_ref()
            .context("Open the reference image first")?;
        let overlay = TractOverlay::load(path, volume)?;
        let count = overlay.streamline_count();
        self.overlays.tracts = Some(overlay);
        Ok(format!("{count} intersecting streamlines. Verify alignment. Tract files have no DICOM frame identifier."))
    }

    pub(crate) fn attach_pet(&mut self, path: &Path, alpha: f32) -> Result<String> {
        ensure!(
            alpha.is_finite() && alpha > 0. && alpha <= 1.,
            "PET opacity must be in (0, 1]"
        );
        let primary = self
            .loaded
            .as_ref()
            .context("Open a reference image first")?;
        let pet = load_volume_from_path(path)?;
        ensure!(
            pet.modality.as_deref() == Some("PT"),
            "Select one PET acquisition"
        );
        let meta = pet.metadata.as_deref().context("Missing PET metadata")?;
        let (high, units) =
            if ClassicPetDisplay::for_volume(&pet).is_some() || meta.enhanced_pet_suv.is_some() {
                (10., "PET SUVbw")
            } else {
                let max = pet
                    .data
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .fold(0_f32, f32::max);
                ensure!(max > 0., "No positive PET signal");
                (
                    f64::from(max),
                    if meta.pet_pixels_in_bq_per_ml {
                        "PET Bq/mL"
                    } else {
                        "PET modality units"
                    },
                )
            };
        let window = WindowLevel::new(high * 0.5, high);
        // Validate before replacing a working overlay.
        crate::render::fusion::validate_pet_pair(primary, &pet)?;
        let status = pet.load_status(format!(
            "{units} · {:.0}% opacity. Measurements use the primary image.",
            alpha * 100.
        ));
        self.overlays.pet = Some(Box::new(Pet {
            volume: pet,
            window,
            units,
            alpha,
        }));
        Ok(status)
    }
}
