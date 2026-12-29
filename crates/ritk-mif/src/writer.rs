//! MRtrix `.mif` image writer.
//!
//! Writes the MRtrix3 `.mif` container format: text header (key: value)
//! terminated by `END`, followed by raw binary voxel data in the declared
//! datatype and layout.

use anyhow::{anyhow, Context, Result};
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write a 3‑D [`Image`] to a `.mif` file.
///
/// # Format
///
/// MRtrix3 header (see the "MRtrix image formats" documentation):
///
/// - `mrtrix image` magic
/// - `dim: nx,ny,nz` (X, Y, Z order — MRtrix convention)
/// - `vox: sx,sy,sz` (voxel sizes in mm)
/// - `layout: +0,+1,+2` (x fastest)
/// - `datatype: Float32LE`
/// - three `transform:` lines (image-mm → scanner-RAS, unit columns)
/// - `file: . N` with `N` the absolute byte offset of the payload
/// - `END` then raw binary at byte `N`
///
/// # Spatial metadata
///
/// The transform's columns are RITK's direction columns reordered from
/// `[depth, row, col]` to file `[x, y, z]`, converted from LPS to RAS; its
/// translation is the RAS position of voxel `[0,0,0]`. Spacing goes to `vox`
/// only, as MRtrix3 expects.
pub fn write_mif<B, P>(path: P, image: &Image<f32, B, 3>, backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    let voxels = image.data_cow_on(backend)?;
    write_mif_flat(
        path.as_ref(),
        image.shape(),
        image.spacing(),
        image.origin(),
        image.direction(),
        &[voxels],
    )
}

/// Write an acquisition series to a `.mif` file.
///
/// Multi‑frame `.mif` files carry a fourth axis (`dim` axis 3) with one
/// frame per volume. Volumes are stored one after another, which is the
/// MRtrix3 layout `+0,+1,+2,+3` (x fastest, volumes outermost).
///
/// A single‑volume series writes as a rank‑3 file identical to
/// [`write_mif`].
///
/// # Errors
///
/// Returns an error when `volumes` is empty, when any volume's shape differs
/// from the first, when any volume's origin, spacing, direction or coordinate
/// map differs from the first beyond
/// [`Image::ensure_same_physical_space`]'s tolerances, or when writing fails.
pub fn write_mif_series<B, P>(path: P, volumes: &[Image<f32, B, 3>], backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    let Some((first, rest)) = volumes.split_first() else {
        return Err(anyhow!(
            "write_mif_series: a series requires at least one volume"
        ));
    };

    let shape = first.shape();
    for (index, volume) in rest.iter().enumerate() {
        let position = index + 1;
        if volume.shape() != shape {
            return Err(anyhow!(
                "write_mif_series: volume {position} shape {:?} differs from volume 0 \
                 {shape:?}; a .mif series has one spatial grid",
                volume.shape()
            ));
        }
        // One `transform`, `vox` and Cartesian grid describe every volume, so
        // origin, spacing, direction and coordinate map must all match (#1665).
        first.ensure_same_physical_space(volume).with_context(|| {
            format!(
                "write_mif_series: volume {position} differs from volume 0; \
                 a .mif series has one spatial grid"
            )
        })?;
    }

    let payloads: Vec<_> = volumes
        .iter()
        .map(|v| v.data_cow_on(backend))
        .collect::<Result<Vec<_>, _>>()?;
    write_mif_flat(
        path.as_ref(),
        shape,
        first.spacing(),
        first.origin(),
        first.direction(),
        &payloads,
    )
}

// ── Core serialisation ───────────────────────────────────────────────────

fn write_mif_flat(
    path: &Path,
    shape: [usize; 3],
    spacing: &Spacing<3>,
    origin: &Point<3>,
    direction: &Direction<3>,
    payloads: &[impl std::ops::Deref<Target = [f32]>],
) -> Result<()> {
    let [nz, ny, nx] = shape;
    let nframes = payloads.len();

    let voxels_per_volume = nx
        .checked_mul(ny)
        .and_then(|plane| plane.checked_mul(nz))
        .ok_or_else(|| anyhow!(".mif shape [{nz},{ny},{nx}] voxel count overflows usize"))?;

    for (position, payload) in payloads.iter().enumerate() {
        if payload.len() != voxels_per_volume {
            return Err(anyhow!(
                "write_mif_flat: volume {position} has {} voxels but shape \
                 [{nz},{ny},{nx}] requires {voxels_per_volume}",
                payload.len()
            ));
        }
    }

    let file = std::fs::File::create(path)
        .with_context(|| format!("Cannot create .mif file {:?}", path))?;
    let mut writer = BufWriter::new(file);

    // ── Header ───────────────────────────────────────────────────────────
    let mut header = String::new();
    header.push_str("mrtrix image\n");
    header.push_str("# Written by ritk-mif\n");
    // Dimensions: X, Y, Z [, frames]; volumes are written outermost.
    if nframes > 1 {
        header.push_str(&format!("dim: {nx},{ny},{nz},{nframes}\n"));
        header.push_str(&format!(
            "vox: {},{},{},1\n",
            spacing[2], spacing[1], spacing[0]
        ));
        header.push_str("layout: +0,+1,+2,+3\n");
    } else {
        header.push_str(&format!("dim: {nx},{ny},{nz}\n"));
        header.push_str(&format!(
            "vox: {},{},{}\n",
            spacing[2], spacing[1], spacing[0]
        ));
        header.push_str("layout: +0,+1,+2\n");
    }
    header.push_str("datatype: Float32LE\n");
    for row in &build_transform(origin, direction)[..3] {
        header.push_str(&format!(
            "transform: {},{},{},{}\n",
            row[0], row[1], row[2], row[3]
        ));
    }

    // `file: . N` is measured from byte 0 (MRtrix3), so N depends on its own
    // digit count. Find the fixed point, then align the payload to 4 bytes.
    let mut offset = header.len();
    let mut tail = String::new();
    for _ in 0..4 {
        tail = format!("file: . {offset}\nEND\n");
        let needed = (header.len() + tail.len()).next_multiple_of(4);
        if needed == offset {
            break;
        }
        offset = needed;
    }
    header.push_str(&tail);
    if header.len() > offset {
        return Err(anyhow!(".mif header offset did not converge"));
    }

    writer.write_all(header.as_bytes())?;
    writer.write_all(&vec![0u8; offset - header.len()])?;

    // ── Binary data: volumes one after another, x fastest ────────────────
    for payload in payloads {
        write_le_f32(&mut writer, payload)?;
    }

    writer.flush().context("Failed to flush .mif output file")?;
    Ok(())
}

// ── Transform builder ────────────────────────────────────────────────────

/// Build the MRtrix3 4×4 image-mm → scanner-RAS affine `[row][col]`.
///
/// Columns 0–2 are the unit direction of file axes x, y, z (RITK direction
/// columns 2, 1, 0) and the translation is voxel `[0,0,0]`; both are
/// converted from LPS to RAS by negating the first two components.
fn build_transform(origin: &Point<3>, direction: &Direction<3>) -> [[f64; 4]; 4] {
    const LPS_TO_RAS: [f64; 3] = [-1.0, -1.0, 1.0];
    let d = direction.0;
    let column = |c: usize| [d[(0, c)], d[(1, c)], d[(2, c)]];
    let (dx, dy, dz) = (column(2), column(1), column(0));
    let mut m = [[0.0f64; 4]; 4];
    for r in 0..3 {
        m[r] = [
            dx[r] * LPS_TO_RAS[r],
            dy[r] * LPS_TO_RAS[r],
            dz[r] * LPS_TO_RAS[r],
            origin[r] * LPS_TO_RAS[r],
        ];
    }
    m[3] = [0.0, 0.0, 0.0, 1.0];
    m
}

// ── Byte writing ─────────────────────────────────────────────────────────

fn write_le_f32(writer: &mut impl Write, values: &[f32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    writer.write_all(eunomia::layout::cast_slice(values))?;
    #[cfg(target_endian = "big")]
    {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer.write_all(&bytes)?;
    }
    Ok(())
}

// ── Public writer struct ─────────────────────────────────────────────────────

/// Thin writer struct for `.mif` files.
pub struct MifWriter<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> MifWriter<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B> MifWriter<B>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    pub fn write<P: AsRef<Path>>(&self, path: P, image: &Image<f32, B, 3>) -> Result<()> {
        write_mif(path, image, &self.backend)
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
