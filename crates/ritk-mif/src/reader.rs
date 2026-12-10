//! MRtrix `.mif` image reader.
//!
//! Reads the MRtrix3 `.mif` container format — a text header followed by raw
//! binary voxel data.  Both inline (single-file) and detached (`file:` key
//! pointing to `.mif.dat`) layouts are supported.

use crate::decode;
use crate::header::{
    parse_datatype, parse_dim, parse_f64_vec, parse_layout, parse_mif_header, parse_transform,
    HeaderValue, LayoutAxis, MifHeader,
};
use crate::MifError;
use anyhow::anyhow;
use coeus_core::ComputeBackend;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing, Vector};
use std::io::{BufReader, Read, Seek};
use std::path::{Component, Path, PathBuf};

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
/// The `.mif` `transform` is the MRtrix3 image-mm → scanner-RAS affine with
/// unit direction columns; RITK takes spacing from `vox`, the direction from
/// the normalised columns and converts RAS to LPS. The payload is gathered
/// through the `layout` stride ranks and signs, `scaling: offset,scale` is
/// applied, and the `file: . N` offset is measured from the start of the
/// file. When no `transform` key is present, the `vox` sizes produce
/// axis‑aligned spacing and the origin is zero.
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
    let header_end = reader
        .stream_position()
        .map_err(|source| MifError::PayloadRead {
            path: path.to_path_buf(),
            source,
        })?;

    // ── Required fields ──────────────────────────────────────────────────
    let dim_str = require_entry(&header, "dim")?.as_line();
    let dim = parse_dim(dim_str, 3).map_err(|source| MifError::InvalidField {
        field: "dim",
        source,
    })?;
    if dim.len() > 4 {
        return Err(MifError::InvalidField {
            field: "dim",
            source: anyhow!(
                "{} axes declared; only 3-D volumes and 4-D series are supported",
                dim.len()
            ),
        });
    }

    let nx = dim[0];
    let ny = dim[1];
    let nz = dim[2];
    let nframes = dim.get(3).copied().unwrap_or(1);

    // Every axis, not just the frame count: a zero spatial extent makes
    // `voxels_per_volume` zero. The payload check downstream cannot catch it
    // either, since zero voxels expects zero bytes and a truncated file
    // satisfies that.
    for (axis, extent) in [("x", nx), ("y", ny), ("z", nz), ("frame", nframes)] {
        if extent == 0 {
            return Err(MifError::ZeroExtent { axis });
        }
    }

    // ── Element counts (checked before any other field is trusted) ──────
    let voxels_per_volume = nx
        .checked_mul(ny)
        .and_then(|plane| plane.checked_mul(nz))
        .ok_or(MifError::VoxelCountOverflow { nx, ny, nz })?;
    let total_voxels = voxels_per_volume
        .checked_mul(nframes)
        .ok_or(MifError::SeriesCountOverflow)?;

    // ── Datatype ──────────────────────────────────────────────────────────
    let dt_str = require_entry(&header, "datatype")?.as_line();
    let (elem_size, signed, float) =
        parse_datatype(dt_str).map_err(|source| MifError::InvalidField {
            field: "datatype",
            source,
        })?;
    let is_big_endian = dt_str.trim().to_lowercase().ends_with("be");
    let expected_bytes =
        total_voxels
            .checked_mul(elem_size)
            .ok_or(MifError::ByteCountOverflow {
                count: total_voxels,
                elem_size,
            })?;

    // ── Layout: per-axis stride rank and sign ────────────────────────────
    let layout = match header.entries.get("layout") {
        Some(layout_val) => {
            parse_layout(layout_val.as_line()).map_err(|source| MifError::InvalidField {
                field: "layout",
                source,
            })?
        }
        None => (0..dim.len())
            .map(|rank| LayoutAxis {
                rank,
                reversed: false,
            })
            .collect(),
    };
    if layout.len() != dim.len() {
        return Err(MifError::InvalidField {
            field: "layout",
            source: anyhow!("{} entries for {} image axes", layout.len(), dim.len()),
        });
    }

    // ── Voxel sizes ──────────────────────────────────────────────────────
    let vox_sizes: Option<Vec<f64>> = match header.entries.get("vox") {
        Some(vox_val) => {
            let v = parse_f64_vec(vox_val.as_line()).map_err(|source| MifError::InvalidField {
                field: "vox",
                source,
            })?;
            if v.len() < 3 {
                return Err(MifError::TooFewVoxelSizes { found: v.len() });
            }
            Some(v)
        }
        None => None,
    };

    // ── Spatial metadata (transform) ─────────────────────────────────────
    let (origin, spacing, direction) = match header.entries.get("transform") {
        Some(transform_val) => {
            let matrix = parse_transform(&transform_val.as_block()).map_err(|source| {
                MifError::InvalidField {
                    field: "transform",
                    source,
                }
            })?;
            decompose_transform_affine(&matrix, vox_sizes.as_deref())
        }
        None => {
            // No transform: axis-aligned identity direction, zero origin.
            //
            // The `vox:` field is X, Y, Z (MRtrix3), so it arrives as
            // `[Δcol, Δrow, Δdepth]` and is reversed into RITK
            // `[Δdepth, Δrow, Δcol]`.
            let v = vox_sizes.unwrap_or_else(|| vec![1.0, 1.0, 1.0]);
            (
                Point::new([0.0, 0.0, 0.0]),
                Spacing::new([v[2], v[1], v[0]]),
                Direction::identity(),
            )
        }
    };

    let raw_bytes: Vec<u8> = match header.entries.get("file") {
        // No `file:` key: inline data right after END.
        None => read_payload(reader, 0, expected_bytes, path)?,
        Some(file_val) => {
            // `file: . 512` — inline data at byte 512 *from the start of the
            // file* (MRtrix3). `file: sub-01_dwi.mif.dat 0` — detached data at
            // that offset in the named file.
            let file_spec = file_val.as_line();
            let parts: Vec<&str> = file_spec.split_whitespace().collect();
            let (file_name, offset) = match parts.as_slice() {
                [name] => (*name, 0u64),
                [name, offset, ..] => (
                    *name,
                    offset
                        .parse()
                        .map_err(|source| MifError::InvalidFileOffset { source })?,
                ),
                [] => {
                    return Err(MifError::InvalidFileKey {
                        spec: file_spec.to_owned(),
                    })
                }
            };
            if file_name == "." {
                if offset < header_end {
                    return Err(MifError::InvalidField {
                        field: "file",
                        source: anyhow!(
                            "inline data offset {offset} lies inside the {header_end}-byte \
                             header; MRtrix3 measures it from the start of the file"
                        ),
                    });
                }
                read_payload(reader, offset - header_end, expected_bytes, path)
                    .map_err(|e| absolute_overrun(e, header_end))?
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

    // ── Gather each frame through the layout's strides ───────────────────
    let extents: Vec<usize> = dim.clone();
    let strides = layout_strides(&layout, &extents);
    let start: isize = layout
        .iter()
        .zip(&extents)
        .zip(&strides)
        .filter(|((axis, _), _)| axis.reversed)
        .map(|((_, &n), &stride)| (n as isize - 1) * -stride)
        .sum();
    let step = |axis: usize| strides.get(axis).copied().unwrap_or(0);
    let (sx, sy, sz, sf) = (step(0), step(1), step(2), step(3));
    let mut volume_data: Vec<Vec<f32>> = Vec::with_capacity(nframes);
    for f in 0..nframes {
        let mut volume = Vec::with_capacity(voxels_per_volume);
        for z in 0..nz {
            for y in 0..ny {
                let row = start + f as isize * sf + z as isize * sz + y as isize * sy;
                for x in 0..nx {
                    // In range by construction: the strides permute a dense
                    // block of exactly `total_voxels` elements.
                    volume.push(values[(row + x as isize * sx) as usize]);
                }
            }
        }
        volume_data.push(volume);
    }

    Ok(DecodedMif {
        volumes: volume_data,
        dims: [nz, ny, nx],
        origin,
        spacing,
        direction,
    })
}

/// Signed element strides of each image axis, from the layout ranks.
///
/// The axis ranked 0 has stride ±1; each next rank's stride is the product of
/// the extents of all faster axes. A reversed axis has a negative stride.
fn layout_strides(layout: &[LayoutAxis], extents: &[usize]) -> Vec<isize> {
    let mut by_rank: Vec<usize> = (0..layout.len()).collect();
    by_rank.sort_by_key(|&axis| layout[axis].rank);
    let mut strides = vec![0isize; layout.len()];
    let mut running = 1isize;
    for axis in by_rank {
        strides[axis] = if layout[axis].reversed {
            -running
        } else {
            running
        };
        running *= extents[axis] as isize;
    }
    strides
}

/// Report an inline offset overrun in absolute file bytes.
fn absolute_overrun(error: MifError, header_end: u64) -> MifError {
    match error {
        MifError::OffsetOverrun { offset, available } => MifError::OffsetOverrun {
            offset: offset + header_end,
            available,
        },
        other => other,
    }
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

/// Skips `offset` bytes of `source`, then reads exactly `expected_bytes`.
///
/// The offset is a number on a header line, not a fact about the file, so it
/// is discarded through a sink instead of sizing a buffer: `file: . 4000000000`
/// in a 300-byte file once zero-filled 4 GB and succeeded. Copying is bounded
/// by the bytes that arrive, so an overstated offset fails as
/// [`MifError::OffsetOverrun`]. Reading stops at `expected_bytes`.
fn read_payload(
    mut source: impl Read,
    offset: u64,
    expected_bytes: usize,
    path: &Path,
) -> Result<Vec<u8>, MifError> {
    let read_error = |source| MifError::PayloadRead {
        path: path.to_path_buf(),
        source,
    };
    let skipped = std::io::copy(&mut source.by_ref().take(offset), &mut std::io::sink())
        .map_err(read_error)?;
    if skipped != offset {
        return Err(MifError::OffsetOverrun {
            offset,
            available: skipped,
        });
    }
    let mut bytes = Vec::new();
    source
        .take(u64::try_from(expected_bytes).unwrap_or(u64::MAX))
        .read_to_end(&mut bytes)
        .map_err(read_error)?;
    if bytes.len() < expected_bytes {
        return Err(MifError::PayloadTooShort {
            actual: bytes.len(),
            expected: expected_bytes,
        });
    }
    Ok(bytes)
}

// ── Transform decomposition ──────────────────────────────────────────────

/// Decompose an MRtrix3 `transform` into RITK `origin`, `spacing` and
/// `direction`.
///
/// The MRtrix3 transform maps image coordinates *in millimetres* to scanner
/// RAS: its 3×3 part holds unit-norm direction columns ("the voxel size is
/// not taken into account, and the image axes are always normalised to unit
/// amplitude") and its translation is the position of voxel `[0,0,0]`. So
/// spacing comes from `vox`, the columns are normalised (as MRtrix's own
/// `sanitise_transform` does, which also keeps files from older ritk-mif
/// releases with spacing folded into the columns readable), and RAS is
/// converted to RITK's LPS by negating the first two rows. Columns are
/// reordered from file `[x, y, z]` to RITK `[depth, row, col]`.
fn decompose_transform_affine(
    matrix: &[[f64; 4]; 4],
    vox_sizes: Option<&[f64]>,
) -> (Point<3>, Spacing<3>, Direction<3>) {
    const RAS_TO_LPS: [f64; 3] = [-1.0, -1.0, 1.0];
    let column = |c: usize| -> ([f64; 3], f64) {
        let v = [matrix[0][c], matrix[1][c], matrix[2][c]];
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let fallback = {
            let mut e = [0.0; 3];
            e[c] = 1.0;
            e
        };
        let unit = if norm > 0.0 {
            [v[0] / norm, v[1] / norm, v[2] / norm]
        } else {
            fallback
        };
        let lps = [
            unit[0] * RAS_TO_LPS[0],
            unit[1] * RAS_TO_LPS[1],
            unit[2] * RAS_TO_LPS[2],
        ];
        (lps, norm)
    };
    let (dx, nx) = column(0);
    let (dy, ny) = column(1);
    let (dz, nz) = column(2);

    let direction = Direction::from_columns([Vector::new(dz), Vector::new(dy), Vector::new(dx)]);
    let origin = Point::new([
        matrix[0][3] * RAS_TO_LPS[0],
        matrix[1][3] * RAS_TO_LPS[1],
        matrix[2][3] * RAS_TO_LPS[2],
    ]);
    // `vox` is authoritative; without it, fall back to the column norms
    // (non-unit only in files that folded spacing into the transform).
    let size = |axis: usize, norm: f64| match vox_sizes {
        Some(v) => v[axis],
        None if norm > 0.0 => norm,
        None => 1.0,
    };
    let spacing = Spacing::new([size(2, nz), size(1, ny), size(0, nx)]);
    (origin, spacing, direction)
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
