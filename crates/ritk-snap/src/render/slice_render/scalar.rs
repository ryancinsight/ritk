//! A source slice and its native fusion overlay share one modality display.

use super::{GrayscalePresentation, LoadedVolume, SliceVoi, WindowLevel};

pub(in crate::render) struct SourceDisplay<'a> {
    volume: &'a LoadedVolume,
    presentation: GrayscalePresentation,
    voi: SliceVoi<'a>,
    exact_window: Option<WindowLevel>,
}

impl<'a> SourceDisplay<'a> {
    pub(in crate::render) fn new(
        volume: &'a LoadedVolume,
        presentation: GrayscalePresentation,
        voi: SliceVoi<'a>,
    ) -> Self {
        // Scan once per plane. A table indexes the calibrated value itself.
        let exact_window = match voi {
            SliceVoi::Window(window)
                if volume
                    .metadata
                    .as_deref()
                    .is_some_and(|m| m.slices.iter().any(|s| s.exact_pixels.is_some())) =>
            {
                Some(window)
            }
            _ => None,
        };
        Self {
            volume,
            presentation,
            voi,
            exact_window,
        }
    }

    /// Padding has no intensity. A source pane draws it black and a fusion
    /// overlay leaves the underlying image intact. A real black sample still
    /// contributes to the blend. File VOI operates in decoded modality units.
    #[inline]
    pub(in crate::render) fn intensity(&self, voxel: [usize; 3], value: f32) -> Option<u8> {
        if self.volume.is_padding_at(voxel) {
            return None;
        }
        // Each window function depends on v - c. Subtract the center in
        // source precision before mapping the offset with a zero center.
        if let Some(window) = self.exact_window
            && let Some(delta) = self.volume.window_offset(voxel, window.center)
        {
            return Some(
                self.presentation
                    .apply(WindowLevel::new(0., window.width), delta),
            );
        }
        Some(self.presentation.apply_voi(self.voi, f64::from(value)))
    }
}
