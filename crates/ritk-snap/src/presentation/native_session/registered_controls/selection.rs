//! Registered image selection and independent layer state transitions.

use super::Control;
use crate::render::registered_slice::{RegisteredImage, RegisteredViewer, RegisteredViewport};
use anyhow::{Context, Result};

pub(super) fn image_index(image: RegisteredImage) -> usize {
    match image {
        RegisteredImage::Primary => 0,
        RegisteredImage::Secondary(i) => i + 1,
    }
}

pub(super) fn from_index(index: usize) -> RegisteredImage {
    if index == 0 {
        RegisteredImage::Primary
    } else {
        RegisteredImage::Secondary(index - 1)
    }
}

// Slot zero clears the overlay. Remaining slots skip the base acquisition.
pub(super) fn overlay_at(slot: usize, base: RegisteredImage) -> Option<RegisteredImage> {
    let index = slot.checked_sub(1)?;
    Some(from_index(index + usize::from(index >= image_index(base))))
}

pub(super) fn image_name(
    model: &RegisteredViewer,
    image: RegisteredImage,
    anonymize: bool,
) -> String {
    if anonymize {
        let index = image_index(image);
        let unit = if model.image_uses_suv(index) {
            " SUVbw"
        } else {
            ""
        };
        return format!("Image {}{unit}", index + 1);
    }
    model
        .image_name(image_index(image))
        .unwrap_or_else(|| "Unavailable".to_owned())
}

pub(super) fn step(index: usize, count: usize, direction: i8) -> usize {
    if direction < 0 {
        index.checked_sub(1).unwrap_or(count - 1)
    } else {
        (index + 1) % count
    }
}

fn select_base(state: &mut RegisteredViewport, next: RegisteredImage) {
    if state.overlay == Some(next) {
        state.overlay = Some(state.base);
    }
    state.base = next;
}

pub(in crate::presentation::native_session) fn apply(
    model: &mut RegisteredViewer,
    pane: usize,
    control: Control,
) -> Result<()> {
    let mut state: RegisteredViewport = *model
        .viewport(pane)
        .context("missing registered viewport")?;
    match control {
        Control::ChooseOverlay(slot) => {
            anyhow::ensure!(slot < model.image_count(), "unknown overlay");
            state.overlay = overlay_at(slot, state.base);
        }
        Control::ChooseBase(index) => {
            anyhow::ensure!(index < model.image_count(), "unknown image");
            select_base(&mut state, from_index(index));
        }
        Control::StepBase(direction) => {
            let index = step(image_index(state.base), model.image_count(), direction);
            select_base(&mut state, from_index(index));
        }
        Control::StepOverlay(direction) => {
            // Slot 0 is no overlay; subsequent slots correspond to image IDs.
            let count = model.image_count() + 1;
            let mut index = state.overlay.map_or(0, |i| image_index(i) + 1);
            loop {
                index = step(index, count, direction);
                if index == 0 || from_index(index - 1) != state.base {
                    break;
                }
            }
            state.overlay = index.checked_sub(1).map(from_index);
        }
        Control::ImageOpacity(value) => state.opacity = f32::from(value) / 100.,
        Control::TogglePetPalette => {
            use crate::render::NamedColorMap;
            model.pet_maps[pane] = match model.pet_maps[pane] {
                NamedColorMap::Hot => NamedColorMap::Grayscale,
                _ => NamedColorMap::Hot,
            };
            return Ok(());
        }
        Control::ToggleLabels => state.labels_visible = !state.labels_visible,
        Control::LabelOpacity(value) => state.label_opacity = f32::from(value) / 100.,
        Control::RotateSurface { .. } | Control::SurfacePreset(_) => {
            anyhow::bail!("surface camera control is not a slice control")
        }
    }
    model.set_viewport(pane, state)
}
