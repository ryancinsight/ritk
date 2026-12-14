//! Shared window/level state transitions for every RITK presentation host.

use super::SnapApp;
use crate::render::FileWindow;
use crate::ui::window_presets::WindowPreset;
use ritk_io::VoiLut;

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
/// Custom presets belong to the shared native and browser Display-menu state.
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
    pub(crate) fn assign_user_window(&mut self, window: FileWindow) -> bool {
        self.window_source = WindowSource::User;
        self.write_window(window)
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
        let plane = self.displayed_plane(0);
        let Some(window) = crate::render::grayscale::file_window_for_plane(volume, 0, plane) else {
            return;
        };
        let _ = self.write_window(window);
    }

    /// The authored VOI LUT of a displayed acquired plane while the window
    /// follows the file. A user window replaces the table until it is reset.
    pub(crate) fn followed_file_table(&self, axis: usize, index: usize) -> Option<VoiLut> {
        if self.window_source != WindowSource::FileFollow {
            return None;
        }
        crate::render::grayscale::file_voi_lut_for_plane(self.loaded.as_ref()?, axis, index)
    }

    fn write_window(&mut self, window: FileWindow) -> bool {
        if self.viewer_state.window == Some(window) {
            return false;
        }
        self.viewer_state.window = Some(window);
        self.bump_visual_revision();
        true
    }

    /// Restore the active acquired image's file window and resume following it.
    ///
    /// Leave the window and its source alone when no source instance owns the
    /// currently displayed plane.
    pub(crate) fn reset_file_window(&mut self) -> bool {
        let index = self.displayed_plane(self.axis);
        let requested = self.loaded.as_ref().and_then(|volume| {
            crate::render::grayscale::file_window_for_plane(volume, self.axis, index)
        });
        let Some(window) = requested else {
            // A plane presented by its table has no window to restore.
            let table = self.loaded.as_ref().and_then(|volume| {
                crate::render::grayscale::file_voi_lut_for_plane(volume, self.axis, index)
            });
            if table.is_none() || self.window_source == WindowSource::FileFollow {
                return false;
            }
            self.window_source = WindowSource::FileFollow;
            self.bump_visual_revision();
            return true;
        };
        self.window_source = WindowSource::FileFollow;
        let _ = self.write_window(window);
        true
    }

    /// Applies a validated clinical window preset and advances the pixel revision.
    ///
    /// PET presets are SUVbw windows. The renderer windows stored values, so
    /// for a classic PET whose pixels are activity concentration (Units BQML)
    /// the preset is converted into stored units through the series' SUV
    /// calibration first (#1255).
    pub(crate) fn apply_preset(&mut self, preset: WindowPreset) -> bool {
        let preset = self.preset_in_stored_units(preset);
        FileWindow::try_display(
            <f32 as eunomia::FloatElement>::from_f64(preset.center),
            <f32 as eunomia::FloatElement>::from_f64(preset.width),
        )
        .is_some_and(|window| self.assign_user_window(window))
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
    pub(crate) fn apply_custom_preset(&mut self, index: usize) -> Result<bool, CustomPresetError> {
        let slot = self
            .custom_presets
            .get(index)
            .copied()
            .ok_or(CustomPresetError::IndexOutOfRange { index })?;
        let window = slot.ok_or(CustomPresetError::SlotEmpty { index })?;
        Ok(self.assign_user_window(window))
    }

    /// Saves the current window into one custom slot and returns that slot.
    ///
    /// `None` fills the first empty slot; `Some(index)` overwrites that slot.
    pub(crate) fn save_custom_preset(
        &mut self,
        index: Option<usize>,
    ) -> Result<usize, CustomPresetError> {
        let values = self.viewer_state.file_window();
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
    pub(crate) fn custom_preset_index(&self) -> Option<usize> {
        let current = self.viewer_state.file_window();
        self.custom_presets
            .iter()
            .position(|slot| *slot == Some(current))
    }
}
