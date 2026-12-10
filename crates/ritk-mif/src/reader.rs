//! MRtrix `.mif` image reader.
//!
//! Reads the MRtrix3 `.mif` container format — a text header followed by raw
//! binary voxel data.  Both inline (single-file) and detached (`file:` key
//! pointing to `.mif.dat`) layouts are supported.

use crate::decode;
use crate::header::{
    parse_datatype, parse_dim, parse_f64_vec, parse_layout, parse_mif_header, parse_transform,
    HeaderValue, MifHeader,
};
use crate::MifError;
use anyhow::anyhow;
use coeus_core::ComputeBackend;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use std::io::BufReader;
use std::path::{Component, Path, PathBuf};

mod payload;
mod transform;

use payload::read_payload;
use transform::decompose_transform_affine;

/// Decoded `.mif` voxel data: one flat `[Z, Y, X]` volume per frame,
/// sharing one spatial grid.
struct DecodedMif {
    volumes: Vec<Vec<f32>>,
    dims: [usize; 3],
    origin: Point<3>,
    spacing: Spacing<3>,
    direction: Direction<3>,
}

impl DecodedMif {
    fn into_single_volume(mut self) -> Result<DecodedMif, MifError> {
        if self.volumes.len() != 1 {
            return Err(MifError::MultiFrame {
                frames: self.volumes.len(),
            });
        }
        self.volumes.truncate(1);
        Ok(self)
    }

    fn single_volume_data(mut self) -> Vec<f32> {
        self.volumes
            .pop()
            .expect("invariant: single_volume_data follows into_single_volume")
    }
}

// ── Public API ──────────────────────────────────────────────────────────

/// Read a `.mif` file into a single 3‑D [`Image`].
///
/// Rejects multi-frame files; use [`read_mif_series`] for diffusion or
/// time‑series data.
///
/// # Spatial convention
///
/// The `.mif` `transform` is a 4×4 voxel→scanner (world) affine.  RITK
/// stores the equivalent as `origin` + `spacing` + `direction` through the
/// same decomposition the other format crates use.  When no `transform` key
/// is present, the `vox` sizes produce axis‑aligned spacing and the origin is
/// zero.
///
/// # Errors
///
/// Returns [`MifError::MultiFrame`] for a multi-frame file,
/// [`MifError::DetachedPathNotConfined`] for a detached `file:` name that is
/// absolute or contains `..`, and a header variant for each malformed or
/// missing key.
///
/// # Detached data
///
/// A `file:` name other than `.` is read relative to the header's directory
/// and must stay inside it: it may be a sibling name or a path of plain
/// subdirectories (`data/volume.dat`), and may not carry a drive or UNC
/// prefix, a root, or a `..` component. The check is lexical; it does not
/// resolve symbolic links.
pub fn read_mif<B: ComputeBackend, P: AsRef<Path>>(
    path: P,
    backend: &B,
) -> Result<Image<f32, B, 3>, MifError> {
    let decoded = decode_mif(path.as_ref())?.into_single_volume()?;
    // Extract fields before consuming `decoded` for its data.
    let dims = decoded.dims;
    let origin = decoded.origin;
    let spacing = decoded.spacing;
    let direction = decoded.direction;
    let data = decoded.single_volume_data();
    Image::from_flat_on(data, dims, origin, spacing, direction, backend)
        .map_err(|source| MifError::Image { source })
}

/// Read a `.mif` acquisition series as one image per volume.
///
/// Multi‑frame `.mif` files (diffusion, time series) carry one non‑spatial
/// axis — by convention axis 3 — whose extent is the frame count.  A
/// single‑frame file is a one‑volume series.
///
/// Every returned image shares the file's single spatial grid.
///
/// # Errors
///
/// Returns [`MifError::DetachedPathNotConfined`] for a detached `file:` name
/// that is absolute or contains `..` (see [`read_mif`]), and a header variant
/// for each malformed or missing key.
pub fn read_mif_series<B: ComputeBackend, P: AsRef<Path>>(
    path: P,
    backend: &B,
) -> Result<Vec<Image<f32, B, 3>>, MifError> {
    let DecodedMif {
        volumes,
        dims,
        origin,
        spacing,
        direction,
    } = decode_mif(path.as_ref())?;

    volumes
        .into_iter()
        .map(|data| {
            Image::from_flat_on(data, dims, origin, spacing, direction, backend)
                .map_err(|source| MifError::Image { source })
        })
        .collect()
}

// ── Internal decode ─────────────────────────────────────────────────────

/// Resolve a detached `file:` name against the directory holding the header.
///
/// The name is header content, not caller input, and `Path::join` discards its
/// base when the argument is absolute. Only [`Component::Normal`] and
/// [`Component::CurDir`] components keep the result inside the header's
/// directory; a drive or UNC prefix, a root, and `..` each leave it.
fn detached_data_path(header_path: &Path, name: &str) -> Result<PathBuf, MifError> {
    let name = Path::new(name);
    let confined = name
        .components()
        .all(|component| matches!(component, Component::Normal(_) | Component::CurDir));
    if !confined {
        return Err(MifError::DetachedPathNotConfined {
            path: name.to_path_buf(),
        });
    }
    Ok(header_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name))
}

fn decode_mif(path: &Path) -> Result<DecodedMif, MifError> {
    let file = std::fs::File::open(path).map_err(|source| MifError::Open {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let header = parse_mif_header(&mut reader).map_err(|source| MifError::Header { source })?;

    // ── Required fields ──────────────────────────────────────────────────
    let dim_str = require_entry(&header, "dim")?.as_line();
    let dim = parse_dim(dim_str, 3).map_err(|source| MifError::InvalidField {
        field: "dim",
        source,
    })?;

    let nx = dim[0];
    let ny = if dim.len() > 1 { dim[1] } else { 1 };
    let nz = if dim.len() > 2 { dim[2] } else { 1 };
    let nframes = if dim.len() > 3 { dim[3] } else { 1 };

    // Every axis, not just the frame count: a zero spatial extent makes
    // `voxels_per_volume` zero, and `Vec::chunks(0)` panics. The payload check
    // downstream cannot catch it either, since zero voxels expects zero bytes
    // and a truncated file satisfies that.
    for (axis, extent) in [("x", nx), ("y", ny), ("z", nz), ("frame", nframes)] {
        if extent == 0 {
            return Err(MifError::ZeroExtent { axis });
        }
    }

    // ── Datatype ──────────────────────────────────────────────────────────
    let dt_str = require_entry(&header, "datatype")?.as_line();
    let (elem_size, signed, float) =
        parse_datatype(dt_str).map_err(|source| MifError::InvalidField {
            field: "datatype",
            source,
        })?;

    // Determine endianness from the datatype string suffix.
    let is_big_endian = dt_str.trim().to_lowercase().ends_with("be");

    // ── Layout ────────────────────────────────────────────────────────────
    let layout = if let Some(layout_val) = header.entries.get("layout") {
        parse_layout(layout_val.as_line()).map_err(|source| MifError::InvalidField {
            field: "layout",
            source,
        })?
    } else {
        // Default contiguous layout: [+0,+1,+2,+3] for 4-D, etc.
        let ndim = if nframes > 1 { 4 } else { 3 };
        (0..ndim).map(|i| i as isize).collect()
    };

    // ── Voxel sizes ──────────────────────────────────────────────────────
    let vox_sizes: Vec<f64> = if let Some(vox_val) = header.entries.get("vox") {
        let v = parse_f64_vec(vox_val.as_line()).map_err(|source| MifError::InvalidField {
            field: "vox",
            source,
        })?;
        if v.len() < 3 {
            return Err(MifError::TooFewVoxelSizes { found: v.len() });
        }
        v
    } else {
        vec![1.0, 1.0, 1.0]
    };

    // ── Spatial metadata (transform) ─────────────────────────────────────
    let (origin, spacing, direction) = if let Some(transform_val) = header.entries.get("transform")
    {
        let matrix = parse_transform(&transform_val.as_block()).map_err(|source| {
            MifError::InvalidField {
                field: "transform",
                source,
            }
        })?;
        decompose_transform_affine(&matrix, &vox_sizes)
    } else {
        // No transform: axis-aligned identity direction, zero origin.
        //
        // The `vox:` field is X, Y, Z (MRtrix3), so it arrives as
        // `[Δcol, Δrow, Δdepth]` and must be reversed into RITK
        // `[Δdepth, Δrow, Δcol]` — the same order `decompose_transform_affine`
        // derives from a transform block. Reading the three components through
        // index-for-index transposes the spacing, and the round-trip suite
        // cannot see it: `write_mif` always emits a `transform:`, so this
        // branch is reached only by files this crate did not write.
        (
            Point::new([0.0, 0.0, 0.0]),
            Spacing::new([vox_sizes[2], vox_sizes[1], vox_sizes[0]]),
            Direction::identity(),
        )
    };

    // ── Binary data ──────────────────────────────────────────────────────
    let voxels_per_volume = nx
        .checked_mul(ny)
        .and_then(|plane| plane.checked_mul(nz))
        .ok_or(MifError::VoxelCountOverflow { nx, ny, nz })?;
    let total_voxels = voxels_per_volume
        .checked_mul(nframes)
        .ok_or(MifError::SeriesCountOverflow)?;
    let expected_bytes =
        total_voxels
            .checked_mul(elem_size)
            .ok_or(MifError::ByteCountOverflow {
                count: total_voxels,
                elem_size,
            })?;

    let raw_bytes: Vec<u8> = match header.entries.get("file") {
        // Inline data right after END, read from the current reader position.
        None => read_payload(reader, 0, expected_bytes, path)?,
        Some(file_val) => {
            // "file: . 2" means data starts at byte offset 2 after the header.
            // "file: sub-01_dwi.mif.dat 0" means a detached file.
            let file_spec = file_val.as_line();
            let parts: Vec<&str> = file_spec.split_whitespace().collect();
            let [file_name, offset, ..] = parts.as_slice() else {
                return Err(MifError::InvalidFileKey {
                    spec: file_spec.to_owned(),
                });
            };
            let offset: u64 = offset
                .parse()
                .map_err(|source| MifError::InvalidFileOffset { source })?;
            if *file_name == "." {
                read_payload(reader, offset, expected_bytes, path)?
            } else {
                let data_path = detached_data_path(path, file_name)?;
                let data_file =
                    std::fs::File::open(&data_path).map_err(|source| MifError::PayloadRead {
                        path: data_path.clone(),
                        source,
                    })?;
                read_payload(
                    BufReader::new(data_file),
                    offset,
                    expected_bytes,
                    &data_path,
                )?
            }
        }
    };

    // ── Decode to f32 and apply `scaling: offset,scale` ──────────────────
    let mut values = decode::decode_bytes(
        &raw_bytes,
        elem_size,
        signed,
        float,
        total_voxels,
        is_big_endian,
    )?;
    if let Some(scaling) = header.entries.get("scaling") {
        let s = parse_f64_vec(scaling.as_line()).map_err(|source| MifError::InvalidField {
            field: "scaling",
            source,
        })?;
        let &[intercept, slope] = s.as_slice() else {
            return Err(MifError::InvalidField {
                field: "scaling",
                source: anyhow!("expected 'offset,scale', got {} values", s.len()),
            });
        };
        if intercept != 0.0 || slope != 1.0 {
            for v in &mut values {
                *v = (intercept + slope * f64::from(*v)) as f32;
            }
        }
    }

    // ── De-interleave frames ─────────────────────────────────────────────
    // MRtrix data is stored with the fastest-varying axis determined by
    // the layout.  For a contiguous 4-D file with layout +0,+1,+2,+3
    // this means axis 3 varies fastest (interleaved by frame).
    let mut volume_data: Vec<Vec<f32>> = Vec::with_capacity(nframes);
    for _ in 0..nframes {
        volume_data.push(Vec::with_capacity(voxels_per_volume));
    }

    // Determine the frame stride from the layout.
    // By convention, the non-spatial axis (index 3) has the slowest or
    // fastest stride.  For contiguous data, layout +0,+1,+2,+3 means
    // axes 0,1,2,3 in order, so frame index is the innermost loop
    // (frames are interleaved per-voxel).
    if nframes > 1 && layout.len() >= 4 {
        // axis-3 (frame) varies fastest: for each voxel, iterate frames.
        for chunk in values.chunks(nframes) {
            for (fi, &val) in chunk.iter().enumerate() {
                volume_data[fi].push(val);
            }
        }
    } else {
        // Single frame or frames-outermost: contiguous volumes.
        for (fi, chunk) in values.chunks(voxels_per_volume).enumerate() {
            volume_data[fi].extend_from_slice(chunk);
        }
    }

    Ok(DecodedMif {
        volumes: volume_data,
        dims: [nz, ny, nx],
        origin,
        spacing,
        direction,
    })
}

fn require_entry<'h>(
    header: &'h MifHeader,
    field: &'static str,
) -> Result<&'h HeaderValue, MifError> {
    header
        .entries
        .get(field)
        .ok_or(MifError::MissingField { field })
}

// ── Public reader struct ────────────────────────────────────────────────────

/// Thin reader struct for `.mif` files.
pub struct MifReader;

impl MifReader {
    /// Read a `.mif` file at `path` into an [`Image`] on `backend`.
    pub fn read<B: ComputeBackend, P: AsRef<Path>>(
        &self,
        path: P,
        backend: &B,
    ) -> Result<Image<f32, B, 3>, MifError> {
        read_mif(path, backend)
    }
}

#[cfg(test)]
#[path = "reader_tests.rs"]
mod tests;
