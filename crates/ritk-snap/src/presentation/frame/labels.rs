//! Compose a label plane on the acquisition grid, before display transforms.

use super::PresentationFrame;
use crate::label::LabelEditor;
use crate::ui::{axis_slice_dimensions, map_view_row_col_to_voxel};
use anyhow::{ensure, Context, Result};
use ritk_annotation::{LabelId, Visibility};
use std::collections::HashMap;

impl PresentationFrame {
    pub(crate) fn overlay_labels(
        &mut self,
        editor: Option<&LabelEditor>,
        shape: [usize; 3],
        axis: usize,
        plane: usize,
    ) -> Result<()> {
        let Some(editor) = editor else { return Ok(()) };
        let map = editor.current_map();
        let (width, height) = axis_slice_dimensions(shape, axis).context("invalid label axis")?;
        ensure!(
            map.shape.0 == shape
                && plane < shape[axis]
                && width == usize::try_from(self.width)?
                && height == usize::try_from(self.height)?,
            "label grid does not match the displayed slice"
        );
        // IDs are sparse. Index only visible entries, independent of the
        // largest ID, so each pixel needs at most one table lookup.
        let mut palette = HashMap::new();
        palette
            .try_reserve(map.table.len())
            .context("reserve visible label colors")?;
        for entry in map.table.entries() {
            if entry.id != LabelId::BACKGROUND && entry.visible == Visibility::Visible {
                palette.insert(entry.id, entry.color.0);
            }
        }
        if palette.is_empty() {
            return Ok(());
        }
        for (i, pixel) in self.rgba.chunks_exact_mut(4).enumerate() {
            let voxel = map_view_row_col_to_voxel(axis, plane, i / width, i % width);
            let id = map.label_at(voxel);
            if id != LabelId::BACKGROUND
                && let Some(&color) = palette.get(&id)
            {
                compose(pixel, color);
            }
        }
        Ok(())
    }
}

/// Straight RGBA source-over. Both weights have denominator 255² and
/// sum to at most 255². Divide by the unrounded sum to recover straight
/// channels. Each numerator including rounding is below 2²⁴.
pub(crate) fn compose(pixel: &mut [u8], color: [u8; 4]) {
    let opacity = u32::from(color[3]);
    if opacity == 0 {
        return;
    }
    let front = opacity * 255;
    let back = (255 - opacity) * u32::from(pixel[3]);
    let sum = front + back;
    for (dst, src) in pixel[..3].iter_mut().zip(color) {
        let value = u32::from(src) * front + u32::from(*dst) * back;
        *dst = u8::try_from((value + sum / 2) / sum).expect("convex combination of bytes");
    }
    pixel[3] = u8::try_from((sum + 127) / 255).expect("normalized opacity");
}
