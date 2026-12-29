//! Patient-space overlays belong to one panel and are discarded on volume replacement.
pub(crate) mod fusion;
pub(crate) use fusion::PetRegions;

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

/// Only a source or a matched plane provides an image for label composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Source,
    Matched(fusion::Opacity),
    Unavailable,
}

impl Comparison {
    pub(crate) fn label(self) -> Option<&'static str> {
        match self {
            Self::Source => None,
            Self::Matched(opacity) => Some(opacity.label()),
            Self::Unavailable => Some("Fusion unavailable"),
        }
    }
}

#[derive(Default)]
pub(crate) struct Overlays {
    fusion: Option<Box<fusion::Fusion>>,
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
    // A derived pane has one labeled comparison. Never obscure its
    // unavailable plane with activity or streamlines from a third input.
    pub(crate) fn require_source(&self) -> Result<()> {
        ensure!(
            !self.has_fusion(),
            "Select a source pane to add PET or tracts"
        );
        Ok(())
    }

    pub(crate) fn clear_imports(&mut self) {
        self.tracts = None;
        self.pet = None;
    }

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
    pub(crate) fn export_pet(&self, parent: &Path) -> Result<String> {
        let pet = self.pet.as_ref().context("Load a PET overlay first")?;
        let path = pet.volume.export_corrected_series(parent)?;
        Ok(format!(
            "Derived PET saved in {}. Patient identifiers retained.",
            path.display()
        ))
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
        self.overlays.require_source()?;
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
        self.overlays.require_source()?;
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
                let high = activity_window(&pet)?;
                (
                    high,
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

// A few intense voxels can wash out most of a whole-body study. Use a
// bounded histogram to window the positive, non-padding signal.
fn activity_window(pet: &LoadedVolume) -> Result<f64> {
    let samples = || {
        pet.data.iter().copied().enumerate().filter_map(|(i, x)| {
            (x.is_finite() && x > 0. && pet.padding.is_padding(i) != Some(true))
                .then_some(f64::from(x))
        })
    };
    let max = samples().fold(0_f64, f64::max);
    ensure!(max > 0., "No positive PET signal");
    let mut bins = [0_usize; 2048];
    let mut count = 0;
    for x in samples() {
        bins[((x / max) * 2047.) as usize] += 1;
        count += 1;
    }
    let mut tail = count / 200;
    for (i, n) in bins.into_iter().enumerate().rev() {
        if n > tail {
            return Ok(max * (i + 1) as f64 / 2048.);
        }
        tail -= n;
    }
    Ok(max)
}
