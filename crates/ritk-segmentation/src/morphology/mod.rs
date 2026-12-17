//! Binary morphological operations.
//!
//! Provides six binary morphological filters operating on foreground
//! masks (0.0 = background, 1.0 = foreground):
//!
//! - []:          output\[x\] = 1 iff ALL neighbors within radius are 1.
//! - []:         output\[x\] = 1 iff ANY neighbor within radius is 1.
//! - []:          erosion followed by dilation (removes small foreground regions).
//! - []:          dilation followed by erosion (fills small background holes).
//! - []:        fills all enclosed background holes via border flood-fill.
//! - []:  boundary extraction = dilation AND NOT erosion.
//!
//! All operations are implemented CPU-side via  and manual neighborhood
//! enumeration, supporting D=1, D=2, and D=3 images (BinaryFillHoles and
//! MorphologicalGradient support D=3 only).

/// Binary-mask foreground threshold: voxels with value strictly above this threshold
/// are foreground; those at or below are background. Every operation in this
/// module uses `ritk_filter::morphology::Foreground::BINARY_MASK`, this
/// threshold (#1471).
pub(crate) const FOREGROUND_THRESHOLD: f32 = 0.5;

/// Promote a rank-1/2/3 shape to the shared `[z, y, x]` core of
/// `ritk_filter::morphology`, with zero radius on the added axes.
///
/// # Panics
///
/// Panics for ranks other than 1, 2, 3.
fn promote(shape: &[usize], radius: usize, op: &str) -> ([usize; 3], [usize; 3]) {
    match *shape {
        [nx] => ([1, 1, nx], [0, 0, radius]),
        [ny, nx] => ([1, ny, nx], [0, radius, radius]),
        [nz, ny, nx] => ([nz, ny, nx], [radius; 3]),
        _ => panic!(
            "{op}: unsupported dimensionality D={}; only D=1,2,3 are supported",
            shape.len()
        ),
    }
}

fn ensure_finite_mask(values: &[f32]) -> anyhow::Result<()> {
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        anyhow::bail!("binary mask sample at flat index {index} must be finite, got {value}");
    }
    Ok(())
}

pub mod binary_closing;
pub mod binary_dilation;
pub mod binary_erosion;
pub mod binary_opening;
pub mod fill_holes;
pub mod morphological_gradient;
pub mod skeletonization;

pub use binary_closing::BinaryClosing;
pub use binary_dilation::BinaryDilation;
pub use binary_erosion::BinaryErosion;
pub use binary_opening::BinaryOpening;
pub use fill_holes::BinaryFillHoles;
pub use morphological_gradient::MorphologicalGradient;
pub use skeletonization::Skeletonization;

/// Trait for binary morphological operations.
///
/// Implementors transform a binary mask image (0.0/1.0) into a new binary
/// mask image of the same shape, preserving all spatial metadata.
pub trait MorphologicalOperation<B: ritk_image::tensor::Backend, const D: usize> {
    /// Apply the morphological operation to .
    ///
    /// # Arguments
    /// *  - Binary mask image (values 0.0 for background, 1.0 for foreground).
    ///
    /// # Returns
    /// A new  with the same shape and spatial metadata as ,
    /// containing the morphologically transformed binary mask.
    fn apply(&self, mask: &ritk_image::Image<f32, B, D>) -> ritk_image::Image<f32, B, D>;
}

#[cfg(test)]
#[path = "tests_native.rs"]
mod tests_native;

#[cfg(test)]
#[path = "tests_predicate.rs"]
mod tests_predicate;
