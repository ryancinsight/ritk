//! Analyze 7.5 writer — produces a `.hdr` header file and a `.img` raw-data file.
//!
//! # Format Overview
//!
//! Analyze 7.5 (Mayo Clinic, 1989) stores a 3-D volume as two files sharing the
//! same base name:
//!
//! * `<name>.hdr` — 348-byte binary header (little-endian).
//! * `<name>.img` — raw IEEE-754 single-precision voxel values (little-endian).
//!
//! # Axis Convention
//!
//! The Analyze format stores voxels with X varying fastest and Z varying slowest
//! (column-major for the [X, Y, Z] axis order):
//!
//! ```text
//!   flat_index(ix, iy, iz) = ix + nx·iy + nx·ny·iz
//! ```
//!
//! RITK stores tensors with shape `[nz, ny, nx]` using Z-major order:
//!
//! ```text
//!   flat_index(iz, iy, ix) = iz·ny·nx + iy·nx + ix
//! ```
//!
//! Both layouts produce the **same byte sequence** for equal (nx, ny, nz), so
//! an image on the file axes is written without reordering its raw data. The
//! header fields are set accordingly: `dim[1]=nx`, `dim[2]=ny`, `dim[3]=nz`.
//!
//! # Direction
//!
//! Analyze 7.5 has no direction field: its axes are SPM's default frame,
//! [`analyze_direction`]. An image is first relabeled by the
//! [`SignedAxisPermutation`] nearest its direction (axis transpose, flip and
//! origin move), so every voxel keeps its world point and a header-only reader
//! sees the grid on the axes it runs closest to. A signed axis permutation,
//! identity included, lands exactly on the file axes; an oblique or sheared
//! direction keeps its residual rotation, which only the sidecar carries.
//!
//! # Spatial Metadata
//!
//! RITK's core `spacing` is per tensor axis `[z, y, x]`, while Analyze `pixdim`
//! is file-axis `[x, y, z]`; the writer reverses the columns of the relabeled
//! grid
//! (`pixdim[1]=sx=spacing[2]`, `pixdim[2]=sy=spacing[1]`, `pixdim[3]=sz=spacing[0]`).
//! The core `origin` is already a world-space `[x, y, z]` point and is written
//! to the `originator` field as the nearest SPM 1-based voxel coordinate of
//! world zero, `round(-o/step) + 1` per axis with `step = (sx, -sy, sz)`; see
//! `header::originator` for the saturation and unset rules.
//!
//! # SPM `.mat` sidecar
//!
//! `originator` holds whole voxels, so the writer also emits `<name>.mat`, the
//! exact voxel-to-world affine as SPM and nibabel store it (see
//! `crate::spm_mat`). SPM, nibabel and this crate's reader take the geometry
//! from it; readers without sidecar support (FSL, ITK's Analyze path) still
//! get the nearest whole-voxel origin from the header.

use anyhow::{Context, Result};
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::{ImageMetadata, SignedAxisPermutation};
use ritk_spatial::{Direction, Point, Spacing};

use crate::codec::sibling;
use crate::frame::analyze_direction;
use crate::header::{self, AnalyzeDatatype, AnalyzeHeaderFields};
use crate::spm_mat::{self, PairGeometry};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::mem::size_of;
use std::path::Path;

/// Provenance string the native `f32` writer records in `descrip`.
const NATIVE_DESCRIPTION: &[u8] = b"RITK";

// ── Public API ────────────────────────────────────────────────────────────────

/// Write a 3-D image to an Analyze 7.5 `.hdr` + `.img` file pair.
///
/// `path` must have a `.hdr` extension (or any other extension); the `.img`
/// sibling file is derived by replacing the extension with `.img`.  An existing
/// `.img` file at the derived path is overwritten.
///
/// # Pair atomicity
///
/// The `.img` payload is written and flushed, then the `.mat` sidecar, before
/// the `.hdr` is published, so the header is the commit marker: within one process the write order is
/// fixed, so a failure between the two writes leaves an `.img` with no matching
/// header rather than a header describing a payload that was never written.
/// The orphan is inert — the next successful write replaces it — and the
/// recovery is to re-run the write.  The two files are not staged through
/// temporary names, so a write that fails partway still leaves the partial
/// `.img`; it is never paired with a stale `.hdr`, because the header is only
/// written after the payload succeeds.
///
/// This is **process-crash** ordering, not durability: neither file is
/// `fsync`ed, so a power loss or kernel panic can reorder the two at the
/// storage layer and leave a header whose payload did not survive.  A caller
/// that needs the pair to outlive power loss must `fsync` both paths itself.
///
/// # Geometry
///
/// The `.mat` sidecar holds the exact affine, so an origin between voxels, an
/// origin beyond the `originator` range and an oblique direction all read
/// back exactly through SPM, nibabel and [`crate::read_analyze`]; the header
/// keeps the nearest whole-voxel approximation.
///
/// # Errors
/// Returns an error if:
/// - `path`'s parent directory does not exist.
/// - The image's `direction` has a zero-length, non-finite or linearly
///   dependent column, so it has no voxel-to-world affine.
/// - Any dimension is zero or exceeds `i16::MAX` (32 767).
/// - The image storage length does not match its shape.
/// - Spacing cannot be represented as a positive finite header `f32`, or any
///   spatial metadata is non-finite.
/// - Writing the data, sidecar or header file fails.
pub fn write_analyze<B, P>(path: P, image: &ritk_image::Image<f32, B, 3>, backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    // Analyze 7.5 has no direction field: its axes are SPM's default frame.
    // Relabel onto the nearest signed permutation of it, so the header
    // approximates the grid as closely as whole file axes can; the sidecar
    // keeps the rest.
    let permutation = SignedAxisPermutation::nearest(image.direction(), &analyze_direction())
        .context("Analyze: the image direction has a zero-length or non-finite column")?;
    let vals = image.data_cow_on(backend)?;
    let grid = permutation.reexpress(
        &vals,
        image.shape(),
        image.origin(),
        image.spacing(),
        image.direction(),
    );
    write_analyze_flat(
        path.as_ref(),
        grid.dims,
        &grid.spacing,
        &grid.origin,
        &permutation.reexpress_direction(image.direction()),
        &grid.values,
    )
}

/// Substrate-agnostic Analyze serialization core. Takes flat `[Z, Y, X]` voxels
/// plus the grid geometry so header layout, sidecar and byte order live in
/// exactly one place.
fn write_analyze_flat(
    path: &Path,
    shape: [usize; 3],
    spacing: &Spacing<3>,
    origin: &Point<3>,
    direction: &Direction<3>,
    vals: &[f32],
) -> Result<()> {
    // Derive sibling paths (<base>.hdr, <base>.img, <base>.mat).
    let hdr_path = sibling(path, "hdr");
    let img_path = sibling(path, "img");

    // RITK shape is [nz, ny, nx]; spacing and origin are already in the
    // tensor-axis and world-space orders the header encoder expects.
    let [nz, ny, nx] = shape;
    let voxel_count = nx
        .checked_mul(ny)
        .and_then(|plane| plane.checked_mul(nz))
        .context("Analyze voxel count overflows usize")?;

    // The complete logical input is validated here, before any file exists.
    let geometry = PairGeometry::new(&ImageMetadata::new(*origin, *spacing, *direction))?;
    let hdr = header::encode(&AnalyzeHeaderFields {
        shape,
        spacing: &geometry.spacing,
        origin: &geometry.header_origin,
        datatype: AnalyzeDatatype::Float,
        scale: 1.0,
        description: NATIVE_DESCRIPTION,
    })?;
    let sidecar = spm_mat::encode(&geometry.affine);
    if vals.len() != voxel_count {
        anyhow::bail!(
            "Analyze: image storage length {} does not match shape {:?} ({voxel_count} voxels)",
            vals.len(),
            shape
        );
    }
    voxel_count
        .checked_mul(size_of::<f32>())
        .context("Analyze payload byte count overflows usize")?;

    // ── Write .img (raw f32 little-endian, same memory order as RITK) ─────────
    // RITK layout: flat[iz*ny*nx + iy*nx + ix] — identical to Analyze X-fastest.
    let img_file = File::create(&img_path).context("Failed to create Analyze data file")?;
    let mut img_data = BufWriter::with_capacity(8 * 1024, img_file);
    for v in vals {
        img_data
            .write_all(&v.to_le_bytes())
            .context("Failed to write Analyze voxel data")?;
    }
    img_data.flush().context("Failed to flush Analyze data")?;

    // The sidecar goes before the header, so a published header never sits
    // beside a stale affine from an earlier pair.
    std::fs::write(sibling(path, "mat"), sidecar)
        .context("Failed to write the SPM .mat sidecar")?;
    // Publish the header only after the payload and sidecar were written.
    std::fs::write(&hdr_path, hdr).context("Failed to write Analyze header")?;

    tracing::debug!(
        shape = ?shape,
        "write_analyze: complete"
    );

    Ok(())
}

// ── Analyze writer wrapper type ───────────────────────────────────────────────

/// Write-side type implementing the `ImageWriter` domain trait.
pub struct AnalyzeWriter<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> AnalyzeWriter<B> {
    /// Construct a new writer.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Write an Analyze image through the bound backend.
    pub fn write<P: AsRef<Path>>(&self, path: P, image: &ritk_image::Image<f32, B, 3>) -> Result<()>
    where
        B: Default,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        write_analyze(path, image, &self.backend)
    }
}

#[cfg(test)]
mod tests {
    use super::write_analyze_flat;
    use crate::analyze_direction;
    use anyhow::Result;
    use ritk_spatial::{Direction, Point, Spacing};
    use tempfile::tempdir;

    #[test]
    fn writer_rejects_invalid_input_before_creating_files() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("invalid.hdr");

        let error = write_analyze_flat(
            &path,
            [1, 1, 2],
            &Spacing::new([1.0; 3]),
            &Point::new([0.0; 3]),
            &analyze_direction(),
            &[1.0],
        )
        .expect_err("storage shorter than shape must be rejected");
        assert!(
            error.to_string().contains("storage length 1"),
            "unexpected error: {error:#}"
        );
        assert!(!path.exists());
        assert!(!path.with_extension("img").exists());

        let error = write_analyze_flat(
            &path,
            [1, 0, 1],
            &Spacing::new([1.0; 3]),
            &Point::new([0.0; 3]),
            &analyze_direction(),
            &[],
        )
        .expect_err("zero dimensions must be rejected");
        assert!(
            error.to_string().contains("dimension ny"),
            "unexpected error: {error:#}"
        );
        assert!(!path.exists());
        assert!(!path.with_extension("img").exists());

        let error = write_analyze_flat(
            &path,
            [1, 1, 1],
            &Spacing::new([1.0; 3]),
            &Point::new([0.0, f64::INFINITY, 0.0]),
            &analyze_direction(),
            &[1.0],
        )
        .expect_err("non-finite origin must be rejected");
        assert!(
            format!("{error:#}").contains("origin[y] must be finite"),
            "unexpected error: {error:#}"
        );
        assert!(!path.exists());
        assert!(!path.with_extension("img").exists());

        let error = write_analyze_flat(
            &path,
            [1, 1, 1],
            &Spacing::new([1.0, f64::MAX, 1.0]),
            &Point::new([0.0; 3]),
            &analyze_direction(),
            &[1.0],
        )
        .expect_err("spacing outside the header f32 range must be rejected");
        assert!(
            error.to_string().contains("not representable"),
            "unexpected error: {error:#}"
        );
        assert!(!path.exists());
        assert!(!path.with_extension("img").exists());

        Ok(())
    }

    /// A direction with a zero-length column has no voxel-to-world affine and
    /// is rejected before any file is created. An oblique or sheared
    /// direction is written exactly to the SPM `.mat` sidecar instead (#1670).
    #[test]
    fn writer_rejects_a_degenerate_direction_before_creating_files() -> Result<()> {
        use coeus_core::SequentialBackend;
        use ritk_image::Image;

        let directory = tempdir()?;
        let path = directory.path().join("degenerate.hdr");
        let image = Image::from_flat_on(
            vec![1.0_f32; 2],
            [1, 1, 2],
            Point::new([0.0; 3]),
            Spacing::new([1.0; 3]),
            Direction::from_rows([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            &SequentialBackend,
        )?;
        let error = super::write_analyze(&path, &image, &SequentialBackend)
            .expect_err("a zero direction column has no affine");
        assert!(
            error.to_string().contains("zero-length"),
            "unexpected error: {error:#}"
        );
        for extension in ["hdr", "img", "mat"] {
            assert!(!path.with_extension(extension).exists(), "{extension}");
        }
        Ok(())
    }
}
