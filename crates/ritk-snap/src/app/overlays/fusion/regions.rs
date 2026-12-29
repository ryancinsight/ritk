//! Retain only the current pane's drawn quantitative regions. A display
//! adjustment changes neither the source samples nor their membership.

use super::{Arc, Comparison, LoadedVolume, SnapApp, Weak};
use crate::render::fusion::quantitative::{is_pet, phase_intensity, SuvbwRegion};
use crate::tools::interaction::{Annotation, AnnotationLocation, RoiIntensity};
use anyhow::Result;

#[derive(Clone, Debug)]
pub(crate) struct Region {
    index: usize,
    annotation: Annotation,
    pub(crate) phase_intensity: Option<RoiIntensity>,
    pub(crate) primary: Option<SuvbwRegion>,
    pub(crate) fused: Option<SuvbwRegion>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PetRegions {
    primary: Weak<Vec<f32>>,
    secondary: Option<Weak<Vec<f32>>>,
    available: bool,
    phase: Option<usize>,
    regions: Vec<Region>,
}

impl PetRegions {
    pub(crate) fn refresh(
        &mut self,
        app: &SnapApp,
        primary: &LoadedVolume,
        plane: usize,
        slice: usize,
        comparison: Comparison,
    ) -> Result<()> {
        let secondary = app.overlays.fusion.as_deref();
        let pet = is_pet(primary);
        let fused = secondary.filter(|fusion| is_pet(&fusion.secondary));
        if app.annotations.is_empty() || (!pet && fused.is_none()) {
            *self = Self::default();
            return Ok(());
        }

        // The loaded source owns immutable pixels, geometry and calibration.
        // Weak identities guard reuse across swaps and phase changes without
        // retaining either volume. Paint has checked the entire plane, including
        // drift outside this ROI and any primary replaced since admission.
        let available = comparison != Comparison::Unavailable;
        let phase = app
            .enhanced_pet_selection()
            .map(ritk_io::EnhancedPetSelection::selected_index);
        if self.primary.as_ptr() != Arc::as_ptr(&primary.data)
            || self.secondary.as_ref().map(Weak::as_ptr)
                != secondary.map(|fusion| Arc::as_ptr(&fusion.secondary.data))
            || self.available != available
            || self.phase != phase
        {
            self.primary = Arc::downgrade(&primary.data);
            self.secondary = secondary.map(|fusion| Arc::downgrade(&fusion.secondary.data));
            self.available = available;
            self.phase = phase;
            self.regions.clear();
        }

        let location = AnnotationLocation { plane, slice };
        let mut visible = 0;
        for (index, annotation) in app.annotations.iter().enumerate() {
            if annotation.location() != Some(location)
                || !matches!(
                    annotation,
                    Annotation::RoiRect { .. } | Annotation::RoiEllipse { .. }
                )
            {
                continue;
            }
            if !self
                .regions
                .get(visible)
                .is_some_and(|saved| saved.index == index && saved.annotation == *annotation)
            {
                self.regions.truncate(visible);
                let primary_result = match (pet, available) {
                    (false, _) => None,
                    (true, false) => Some(SuvbwRegion::Unavailable),
                    (true, true) => Some(SuvbwRegion::measure(primary, annotation, None)?),
                };
                let fused_result = match (fused, available) {
                    (None, _) => None,
                    (Some(_), false) => Some(SuvbwRegion::Unavailable),
                    (Some(fusion), true) => {
                        let mapping = fusion.plane(primary, plane, slice)?;
                        Some(SuvbwRegion::measure(primary, annotation, Some(&mapping))?)
                    }
                };
                self.regions.try_reserve(1)?;
                self.regions.push(Region {
                    index,
                    annotation: annotation.clone(),
                    phase_intensity: phase
                        .and_then(|_| phase_intensity(primary, location, annotation)),
                    primary: primary_result,
                    fused: fused_result,
                });
            }
            visible += 1;
        }
        self.regions.truncate(visible);
        Ok(())
    }

    pub(crate) fn get(&self, index: usize, annotation: &Annotation) -> Option<&Region> {
        let slot = self
            .regions
            .binary_search_by_key(&index, |entry| entry.index)
            .ok()?;
        let region = &self.regions[slot];
        (region.annotation == *annotation).then_some(region)
    }
}
