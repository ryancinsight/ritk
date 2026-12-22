//! Rigid scalar registration on borrowed physical grids.
//!
//! Coordinates are [slice, row, column] in voxel space and LPS millimetres
//! in patient space. Output poses map fixed points into the moving image.
//! Keep the partial-volume objective explicit for CT/MR reproducibility.

mod estimate;
mod metric;
mod resample;

pub use estimate::estimate;
pub use resample::resample;

/// A calibrated single-channel image. Implementations borrow their storage.
pub trait ScalarGrid {
    /// Extents in slice, row, column order.
    fn shape(&self) -> [usize; 3];
    /// Contiguous scalar values, column fastest.
    fn data(&self) -> &[f32];
    /// DICOM modality, when known.
    fn modality(&self) -> Option<&str>;
    /// Convert a continuous voxel index to patient millimetres.
    fn voxel_to_patient(&self, index: [f64; 3]) -> [f64; 3];
    /// Convert patient millimetres to a continuous voxel index.
    fn patient_to_voxel(&self, point: [f64; 3]) -> [f64; 3];
    /// Sample with linear interpolation, or nearest for domain selection.
    /// Return None only for locations outside the sampling domain.
    fn sample(&self, index: [f64; 3], linear: bool) -> anyhow::Result<Option<f32>>;
    /// Whether a stored voxel is padding.
    fn is_padding(&self, index: usize) -> bool;
    /// Whether the grid has a padding mask.
    fn has_padding(&self) -> bool;
}

fn validate(grid: &impl ScalarGrid) -> anyhow::Result<()> {
    let shape = grid.shape();
    anyhow::ensure!(
        !shape.contains(&0)
            && shape.into_iter().try_fold(1usize, usize::checked_mul) == Some(grid.data().len()),
        "Invalid scalar grid dimensions."
    );
    Ok(())
}

fn center(grid: &impl ScalarGrid) -> [f64; 3] {
    grid.voxel_to_patient(grid.shape().map(|n| (n - 1) as f64 * 0.5))
}

#[cfg(test)]
mod tests;
