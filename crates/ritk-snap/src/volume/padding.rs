//! Stored-padding queries on a loaded scalar volume.

use crate::LoadedVolume;

impl LoadedVolume {
    /// Whether the scalar voxel was classified as stored padding.
    #[must_use]
    pub fn is_padding_at(&self, [depth_index, row, column]: [usize; 3]) -> bool {
        let [depth, rows, cols] = self.shape;
        if self.channels == 0 || depth_index >= depth || row >= rows || column >= cols {
            return false;
        }
        let Some(index) = depth_index
            .checked_mul(rows)
            .and_then(|row_offset| row_offset.checked_add(row))
            .and_then(|plane| plane.checked_mul(cols))
            .and_then(|plane| plane.checked_add(column))
        else {
            return false;
        };
        self.padding.is_padding(index) == Some(true)
    }

    /// Whether one sample of an extracted display slice is stored padding.
    ///
    /// `flat` is the row-major index produced by [`LoadedVolume::extract_slice`],
    /// and `width` is that extraction's column count.
    #[must_use]
    pub fn is_slice_sample_padding(
        &self,
        axis: usize,
        slice: usize,
        width: usize,
        flat: usize,
    ) -> bool {
        if width == 0 {
            return false;
        }
        let row = flat / width;
        let column = flat % width;
        let clamp = |extent: usize| slice.min(extent.saturating_sub(1));
        let voxel = match axis {
            0 => [clamp(self.shape[0]), row, column],
            1 => [row, clamp(self.shape[1]), column],
            2 => [row, column, clamp(self.shape[2])],
            _ => return false,
        };
        self.is_padding_at(voxel)
    }
}
