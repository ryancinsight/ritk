//! Browser-specific frame rendering for RITK presentation surfaces.

use super::SnapApp;
use crate::presentation::PresentationFrame;
use crate::render::grayscale::SliceVoi;
use crate::render::{
    map_scalar_value, FrameRenderScratch, GrayscalePresentation, ProjectionStatistic,
    SlabProjection,
};
impl SnapApp {
    pub(super) fn render_browser_frame_into(
        &self,
        frame: &mut PresentationFrame,
        scratch: &mut FrameRenderScratch,
    ) -> anyhow::Result<()> {
        let Some(volume) = self.loaded.as_ref() else {
            return Ok(());
        };
        let window_level = self.browser_window_level();
        let slice_index = self.displayed_plane(self.axis);
        let table = self.followed_file_table(self.axis, slice_index);
        let voi = table.map_or(SliceVoi::Window(window_level), SliceVoi::Table);
        frame.render_voi_slice_into(
            volume,
            (self.axis, slice_index),
            voi,
            self.colormap,
            false,
            self.show_graphic_overlays,
            scratch,
        )?;
        frame.overlay_labels(
            self.label_editor.as_ref(),
            volume.shape,
            self.axis,
            slice_index,
        )?;
        frame.apply_zoom_pan(self.zoom, self.pan_offset, &mut scratch.rgba)
    }

    pub(super) fn render_browser_frames_into(
        &self,
        frames: &mut [PresentationFrame],
        scratch: &mut FrameRenderScratch,
    ) -> anyhow::Result<()> {
        let Some(volume) = self.loaded.as_ref() else {
            return Ok(());
        };
        if frames.len() != 3 {
            return Err(anyhow::anyhow!(
                "browser orthogonal presentation requires three frames"
            ));
        }
        let indices = [0_usize, 1, 2].map(|axis| self.displayed_plane(axis));
        for (axis, frame) in frames.iter_mut().enumerate() {
            let table = self.followed_file_table(axis, indices[axis]);
            let window = SliceVoi::Window(self.browser_window_level());
            frame.render_voi_slice_into(
                volume,
                (axis, indices[axis]),
                table.map_or(window, SliceVoi::Table),
                self.colormap,
                false,
                self.show_graphic_overlays,
                scratch,
            )?;
            frame.overlay_labels(
                self.label_editor.as_ref(),
                volume.shape,
                axis,
                indices[axis],
            )?;
            frame.apply_zoom_pan(self.zoom, self.pan_offset, &mut scratch.rgba)?;
        }
        Ok(())
    }

    pub(super) fn render_browser_projection_into(
        &self,
        frame: &mut PresentationFrame,
        statistic: ProjectionStatistic,
        projection_pixels: &mut Vec<f32>,
        scratch: &mut FrameRenderScratch,
    ) -> anyhow::Result<()> {
        let volume = self
            .loaded
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("browser projection has no loaded RITK volume"))?;
        if volume.channels != 1 {
            return Err(anyhow::anyhow!(
                "browser scalar projection requires one channel"
            ));
        }
        let depth = volume
            .shape
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("browser projection volume has no depth axis"))?;
        let center = depth
            .checked_sub(1)
            .ok_or_else(|| anyhow::anyhow!("browser projection volume has no depth samples"))?
            / 2;
        let request = SlabProjection::try_new(volume, 0, center, center)
            .map_err(|error| anyhow::anyhow!("validate browser slab projection: {error}"))?;
        let dimensions = request
            .compute_into(volume, statistic, projection_pixels)
            .map_err(|error| anyhow::anyhow!("compute browser slab projection: {error}"))?;
        let presentation = GrayscalePresentation::for_volume(volume)
            .map_err(|error| anyhow::anyhow!("validate browser grayscale metadata: {error}"))?;
        let byte_len = dimensions[0]
            .checked_mul(dimensions[1])
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("browser projection byte count overflows usize"))?;
        scratch.rgba.resize(byte_len, 0);
        for (index, &value) in projection_pixels.iter().enumerate() {
            if !value.is_finite() {
                let offset = index.checked_mul(4).ok_or_else(|| {
                    anyhow::anyhow!("browser projection pixel offset overflows usize")
                })?;
                scratch.rgba[offset..offset + 4].copy_from_slice(&[0, 0, 0, 255]);
                continue;
            }
            let rgba = map_scalar_value(
                value,
                presentation,
                self.browser_window_level(),
                self.colormap,
            );
            let offset = index.checked_mul(4).ok_or_else(|| {
                anyhow::anyhow!("browser projection pixel offset overflows usize")
            })?;
            scratch.rgba[offset..offset + 4].copy_from_slice(&rgba);
        }
        let width = u32::try_from(dimensions[0])
            .map_err(|_| anyhow::anyhow!("browser projection width exceeds u32"))?;
        let height = u32::try_from(dimensions[1])
            .map_err(|_| anyhow::anyhow!("browser projection height exceeds u32"))?;
        let [_, row_spacing, column_spacing] = volume.spacing;
        let spacing =
            crate::presentation::PresentationSpacing::try_new(row_spacing, column_spacing)
                .map_err(|error| anyhow::anyhow!("validate browser projection spacing: {error}"))?;
        frame.replace_rgba_storage(width, height, spacing, &mut scratch.rgba)
    }

    pub(super) fn browser_window_level(&self) -> crate::render::WindowLevel {
        self.viewer_state.window_level()
    }
}
