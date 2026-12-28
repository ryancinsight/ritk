//! MINC2 writer: HDF5-based 3-D volumetric image export.
//!
//! # HDF5 Structure Written
//!
//! ```text
//! / (root)
//!   └── minc-2.0/ (group)
//!       ├── dimensions/ (group)
//!       │   ├── xspace (group, attrs: start, step, length, direction_cosines)
//!       │   ├── yspace (group, same attrs)
//!       │   └── zspace (group, same attrs)
//!       └── image/ (group)
//!           └── 0/ (group)
//!               └── image (dataset: f32 voxel data, contiguous layout)
//!                   Contiguous little-endian f32 voxels
//! ```
//!
//! # Data Type
//!
//! Voxel data is always written as little-endian IEEE 754 `f32`,
//! consistent with the RITK tensor representation.
//!
//! # direction_cosines
//!
//! Each dimension group carries a single `direction_cosines` attribute
//! encoded as a 1-D HDF5 float array of 3 `f64` values. This is the
//! format the MINC2 reader's `parse_dimension_attrs` expects.

use crate::hdf5_binary::write_minc2_hdf5;
use anyhow::{bail, Context, Result};
use std::path::Path;

// ── Public API ────────────────────────────────────────────────────────────

/// Write a 3-D `Image` as a MINC2 (.mnc) HDF5 file.
///
/// On Unix and Windows publication replaces the directory entry with a
/// new private file. Symlink destinations are refused. Hard links retain
/// the previous contents. This API flushes without waiting for storage
/// synchronization. Use `write_minc_synced` on native platforms when needed.
///
/// # Arguments
///
/// - `image`: the 3-D image to write.
/// - `_backend`: retained for API compatibility. Host storage is read in place.
/// - `path`: output file path (`.mnc` or `.mnc2` extension recommended).
///
/// # Errors
///
/// Returns `Err` when the file cannot be created, tensor data extraction
/// fails, or an I/O error occurs during HDF5 writing.
pub fn write_minc<B, P>(image: &ritk_image::Image<f32, B, 3>, path: P, _backend: &B) -> Result<()>
where
    B: coeus_core::ComputeBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    let output = encode_minc(image, path.as_ref())?;
    #[cfg(any(unix, windows))]
    output.commit_visible().context("publish MINC2 file")?;
    #[cfg(not(any(unix, windows)))]
    drop(output);
    Ok(())
}

/// Stream and publish a MINC2 file with file synchronization. Inspect
/// the returned status for parent-directory durability after publication.
/// A failed directory sync means the file is already visible.
#[cfg(any(unix, windows))]
pub fn write_minc_synced<B, P>(
    image: &ritk_image::Image<f32, B, 3>,
    path: P,
    _backend: &B,
) -> Result<consus_io::staged::Published>
where
    B: coeus_core::ComputeBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    encode_minc(image, path.as_ref())?
        .commit()
        .context("publish synced MINC2 file")
}

fn encode_minc<B>(
    image: &ritk_image::Image<f32, B, 3>,
    path: &Path,
) -> Result<crate::hdf5_binary::Output>
where
    B: coeus_core::ComputeBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    let shape = image.shape();
    let origin = image.origin();
    let spacing = image.spacing();
    let direction = image.direction();
    validate_geometry(shape, origin, spacing, direction)?;
    let region = image.region()?;
    let (starts, cosines) = minc_axes(origin, direction);
    write_minc2_hdf5(path, &region, starts, &cosines)
        .with_context(|| format!("write MINC2 file {path:?}"))
}

/// Per-axis MINC `start` values and world (RAS) direction cosines for an
/// LPS origin and direction: the inverse of
/// [`crate::spatial::build_spatial_metadata`].
///
/// `dir_cosines_a = flip * direction[:, a]` and, because MINC's `start` is
/// the coordinate along the axis's own cosine, `start_a = dir_cosines_a .
/// (flip * origin)` for the orthonormal directions the writer accepts.
fn minc_axes(
    origin: &ritk_spatial::Point<3>,
    direction: &ritk_spatial::Direction<3>,
) -> ([f64; 3], ritk_spatial::Direction<3>) {
    use crate::spatial::flip_ras_lps;
    let origin_ras = flip_ras_lps([origin[0], origin[1], origin[2]]);
    let columns: [[f64; 3]; 3] = std::array::from_fn(|axis| {
        flip_ras_lps([
            direction[(0, axis)],
            direction[(1, axis)],
            direction[(2, axis)],
        ])
    });
    let starts = columns.map(|cosine| {
        cosine
            .iter()
            .zip(origin_ras)
            .map(|(c, o)| c * o)
            .sum::<f64>()
    });
    let cosines = ritk_spatial::Direction::from_columns(columns.map(ritk_spatial::Vector::new));
    (starts, cosines)
}

fn validate_geometry(
    shape: [usize; 3],
    origin: &ritk_spatial::Point<3>,
    spacing: &ritk_spatial::Spacing<3>,
    direction: &ritk_spatial::Direction<3>,
) -> Result<usize> {
    let total_voxels = shape.into_iter().try_fold(1_usize, |product, extent| {
        product
            .checked_mul(extent)
            .context("MINC2 voxel count overflows usize")
    })?;
    if total_voxels == 0 {
        bail!("Cannot write empty MINC2 image (zero voxels)");
    }
    for (axis, extent) in shape.into_iter().enumerate() {
        i32::try_from(extent).with_context(|| {
            format!("MINC2 axis {axis} length {extent} exceeds the i32 length attribute")
        })?;
    }
    total_voxels
        .checked_mul(size_of::<f32>())
        .context("MINC2 voxel byte count overflows usize")?;

    for (axis, coordinate) in origin.as_slice().iter().copied().enumerate() {
        if !coordinate.is_finite() {
            bail!("MINC2 origin axis {axis} is not finite: {coordinate}");
        }
    }
    for axis in 0..3 {
        let step = spacing[axis];
        if !step.is_finite() || step <= 0.0 {
            bail!("MINC2 spacing axis {axis} must be finite and positive, got {step}");
        }
    }
    if direction.iter().any(|value| !value.is_finite()) {
        bail!("MINC2 direction matrix contains a non-finite value");
    }
    if !direction.is_orthogonal() {
        bail!("MINC2 direction matrix must contain orthonormal axis vectors");
    }

    Ok(total_voxels)
}

/// Typed writer wrapping `write_minc` for API consistency.
pub struct MincWriter<B: coeus_core::ComputeBackend> {
    backend: B,
}

impl<B: coeus_core::ComputeBackend> MincWriter<B> {
    /// Construct a writer that extracts image data through `backend`.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Write a 3-D image as a MINC2 file.
    pub fn write<P: AsRef<Path>>(&self, image: &ritk_image::Image<f32, B, 3>, path: P) -> Result<()>
    where
        B: Default,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        write_minc(image, path, &self.backend)
    }
}

#[cfg(test)]
#[path = "tests_writer.rs"]
mod tests;
