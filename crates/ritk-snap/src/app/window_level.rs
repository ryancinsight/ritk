//! Shared window/level state transitions for every RITK presentation host.

use super::SnapApp;
use crate::ui::window_presets::WindowPreset;

/// Who last chose the active window.
///
/// [`WindowSource::FileFollow`] re-reads the displayed acquired plane's file
/// window on every axis-0 slice change. A manual adjustment switches to
/// [`WindowSource::User`] and holds that window until the file window is restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum WindowSource {
    /// Follow the file window of the acquired plane on screen.
    #[default]
    FileFollow,
    /// Keep the window the user chose.
    User,
}

/// Failure to save or apply a numbered custom window/level preset.
///
/// Windows-only: custom presets live in native Display-menu state, which is
/// compiled out on other platforms.
#[cfg(any(windows, target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum CustomPresetError {
    /// The requested slot is outside the numbered custom table.
    #[error("custom window preset slot {index} is outside the numbered table")]
    IndexOutOfRange {
        /// Rejected zero-based custom slot index.
        index: usize,
    },
    /// The requested slot was never saved.
    #[error("custom window preset slot {index} is empty")]
    SlotEmpty {
        /// Zero-based custom slot index with no saved window.
        index: usize,
    },
    /// Every custom slot already holds a saved window.
    #[error("every custom window preset slot is full")]
    NoEmptySlot,
}

impl SnapApp {
    /// Record a window the user chose. Later slice changes leave it in place.
    pub(crate) fn assign_user_window(&mut self, center: f32, width: f32) -> bool {
        self.window_source = WindowSource::User;
        self.write_window(center, width)
    }

    /// Apply the current acquired plane's file window while the user has not
    /// chosen one. A plane with no qualified file window leaves the window as it is.
    pub(crate) fn apply_followed_file_window(&mut self) {
        if self.window_source != WindowSource::FileFollow {
            return;
        }
        let Some(volume) = self.loaded.as_ref() else {
            return;
        };
        let Some(window) = crate::render::grayscale::file_window_for_plane(
            volume,
            0,
            self.viewer_state.slice_index,
        ) else {
            return;
        };
        let _ = self.write_window(window.center, window.width);
    }

    fn write_window(&mut self, center: f32, width: f32) -> bool {
        if self.viewer_state.window_center == Some(center)
            && self.viewer_state.window_width == Some(width)
        {
            return false;
        }
        self.viewer_state.window_center = Some(center);
        self.viewer_state.window_width = Some(width);
        self.bump_visual_revision();
        true
    }

    /// Restore the active acquired image's file window and resume following it.
    ///
    /// Leave the window and its source alone when no source instance owns the
    /// currently displayed plane.
    #[cfg(any(windows, target_arch = "wasm32", feature = "eframe-shell", test))]
    pub(crate) fn reset_file_window(&mut self) -> bool {
        let (index, _) = self.axis_slice_info(self.axis);
        let requested = self.loaded.as_ref().and_then(|volume| {
            crate::render::grayscale::file_window_for_plane(volume, self.axis, index)
        });
        let Some(window) = requested else {
            return false;
        };
        self.window_source = WindowSource::FileFollow;
        if self.browser_window_level_values() != (window.center, window.width) {
            let _ = self.write_window(window.center, window.width);
        }
        true
    }

    /// Applies a validated clinical window preset and advances the pixel revision.
    ///
    /// PET presets are SUVbw windows. The renderer windows stored values, so
    /// for a classic PET whose pixels are activity concentration (Units BQML)
    /// the preset is converted into stored units through the series' SUV
    /// calibration first (#1255).
    pub(crate) fn apply_preset(&mut self, preset: WindowPreset) {
        let preset = self.preset_in_stored_units(preset);
        self.window_source = WindowSource::User;
        self.viewer_state.window_center = Some(preset.center as f32);
        self.viewer_state.window_width = Some(preset.width as f32);
        self.bump_visual_revision();
    }

    /// Map a modality preset into the stored units of the loaded volume.
    fn preset_in_stored_units(&self, preset: WindowPreset) -> WindowPreset {
        if !WindowPreset::pt_presets().contains(&preset) {
            return preset;
        }
        self.loaded
            .as_ref()
            .and_then(crate::dicom::pet::ClassicPetDisplay::for_volume)
            .and_then(crate::dicom::pet::ClassicPetDisplay::stored_per_suv)
            .map_or(preset, |factor| preset.scaled_to_stored_units(factor))
    }

    /// Applies one saved custom window preset and reports whether pixels changed.
    #[cfg(any(windows, target_arch = "wasm32"))]
    pub(crate) fn apply_custom_preset(&mut self, index: usize) -> Result<bool, CustomPresetError> {
        let slot = self
            .custom_presets
            .get(index)
            .copied()
            .ok_or(CustomPresetError::IndexOutOfRange { index })?;
        let (center, width) = slot.ok_or(CustomPresetError::SlotEmpty { index })?;
        Ok(self.assign_user_window(center, width))
    }

    /// Saves the current window into one custom slot and returns that slot.
    ///
    /// `None` fills the first empty slot; `Some(index)` overwrites that slot.
    #[cfg(any(windows, target_arch = "wasm32"))]
    pub(crate) fn save_custom_preset(
        &mut self,
        index: Option<usize>,
    ) -> Result<usize, CustomPresetError> {
        let values = self.browser_window_level_values();
        let slot = match index {
            Some(index) => {
                *self
                    .custom_presets
                    .get_mut(index)
                    .ok_or(CustomPresetError::IndexOutOfRange { index })? = Some(values);
                index
            }
            None => {
                let empty = self
                    .custom_presets
                    .iter()
                    .position(|slot| slot.is_none())
                    .ok_or(CustomPresetError::NoEmptySlot)?;
                self.custom_presets[empty] = Some(values);
                empty
            }
        };
        self.bump_visual_revision();
        Ok(slot)
    }

    /// Returns the custom slot matching the current window, if any.
    #[cfg(any(windows, target_arch = "wasm32"))]
    pub(crate) fn custom_preset_index(&self) -> Option<usize> {
        let current = self.browser_window_level_values();
        self.custom_presets
            .iter()
            .position(|slot| *slot == Some(current))
    }
}
