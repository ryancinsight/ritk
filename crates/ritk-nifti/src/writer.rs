use anyhow::Result;
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use flate2::write::GzEncoder;
use flate2::Compression;
use ritk_image::Image;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::header::{HeaderAxis, HeaderDims, HeaderVersion, NiftiDatatype, NiftiHeader};
use crate::metadata::{build_header, GeometryReading, GridGeometry, HeaderShape};
use crate::shape::checked_voxel_count;
use crate::spatial::direction_row_major;
use crate::{NiftiMetadata, NiftiVersion};

/// Write a label map to a NIfTI-1 file with `DT_UINT32` data type.
///
/// # Spatial convention
///
/// `shape` is `[nz, ny, nx]` (ZYX). `spacing` is `[dz, dy, dx]`.
/// `direction` is the 3x3 direction-cosine matrix in **row-major flat layout**,
/// matching `LoadedVolume::direction`.  The sform affine follows the same
/// convention as [`write_nifti`]: it maps NIfTI file axes `[x,y,z]` to RAS by
/// reordering internal `[depth,row,col]` columns to `[col,row,depth]` and
/// flipping the first two physical rows from LPS to RAS.
///
/// # Errors
///
/// Returns `Err` when `labels.len() != nz * ny * nx`, when the shape cannot be
/// represented by a NIfTI-1 header, or when writing fails.
pub fn write_nifti_labels<P: AsRef<Path>>(
    path: P,
    labels: &[u32],
    shape: [usize; 3],
    origin: [f32; 3],
    spacing: [f32; 3],
    direction: [f32; 9],
) -> Result<()> {
    write_nifti_labels_with_version(
        HeaderVersion::One,
        path,
        labels,
        shape,
        origin,
        spacing,
        direction,
    )
}

/// Write a label map to a NIfTI-2 file with `DT_UINT32` data type.
///
/// This emits a single-file (`n+2`) or paired (`ni2`) NIfTI-2 header
/// and the same ZYX-to-XYZ voxel ordering and LPS-to-RAS sform convention as
/// [`write_nifti_labels`].
pub fn write_nifti2_labels<P: AsRef<Path>>(
    path: P,
    labels: &[u32],
    shape: [usize; 3],
    origin: [f32; 3],
    spacing: [f32; 3],
    direction: [f32; 9],
) -> Result<()> {
    write_nifti_labels_with_version(
        HeaderVersion::Two,
        path,
        labels,
        shape,
        origin,
        spacing,
        direction,
    )
}

fn write_nifti_labels_with_version<P: AsRef<Path>>(
    version: HeaderVersion,
    path: P,
    labels: &[u32],
    shape: [usize; 3],
    origin: [f32; 3],
    spacing: [f32; 3],
    direction: [f32; 9],
) -> Result<()> {
    let [nz, ny, nx] = shape;
    let expected = checked_voxel_count(nx, ny, nz)?;
    if labels.len() != expected {
        anyhow::bail!(
            "write_nifti_labels: labels.len()={} != shape product {}",
            labels.len(),
            expected
        );
    }

    let header = build_header(
        HeaderShape {
            dims: HeaderDims { nx, ny, nz },
            volumes: 1,
            axis: HeaderAxis::Volume,
            datatype: NiftiDatatype::Uint32,
        },
        &GridGeometry {
            origin: origin.map(f64::from),
            spacing: spacing.map(f64::from),
            direction: direction.map(f64::from),
        },
        &NiftiMetadata::for_version(version.into()),
        GeometryReading::Convenience,
    )?;

    write_dataset_with(path, &header, |writer| {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    writer.write_all(&labels[z * ny * nx + y * nx + x].to_le_bytes())?;
                }
            }
        }
        Ok(())
    })
}

/// Write an image to a NIfTI-1 dataset with full sform metadata.
///
/// # Spatial convention
///
/// RITK tensors are ordered `[Z, Y, X]`; NIfTI file axes are `[X, Y, Z]`.
/// The writer emits file columns `[internal X, internal Y, internal Z]`, i.e.
/// `[direction.col(2)*spacing[2], direction.col(1)*spacing[1],
/// direction.col(0)*spacing[0]]`, then converts LPS rows to RAS rows.
pub fn write_nifti<B, P>(path: P, image: &Image<f32, B, 3>, backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    write_nifti_with_metadata(path, image, &NiftiMetadata::default(), backend)
}

/// Write an image to a NIfTI-2 dataset with full sform metadata.
///
/// The reader auto-detects NIfTI-1 and NIfTI-2. This writer is explicit so
/// callers do not silently change on-disk format when NIfTI-1 dimensions still
/// suffice.
pub fn write_nifti2<B, P>(path: P, image: &Image<f32, B, 3>, backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    write_nifti_with_metadata(
        path,
        image,
        &NiftiMetadata::for_version(NiftiVersion::Two),
        backend,
    )
}

/// Write an image with the header fields in `metadata`, as
/// `metadata.version`.
///
/// This is the inverse of [`crate::read_nifti_with_metadata`]: intent,
/// description, display range, slice timing, units, transform codes,
/// non-spatial steps and extensions are written as given, and an unchanged
/// grid keeps its qform and sform exactly (see [`NiftiMetadata`]). A rank-1 or
/// rank-2 source keeps its rank.
///
/// # Errors
///
/// As [`write_nifti`], and when a metadata field does not fit the version.
pub fn write_nifti_with_metadata<B, P>(
    path: P,
    image: &Image<f32, B, 3>,
    metadata: &NiftiMetadata,
    backend: &B,
) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    write_nifti_series_with_metadata(path, std::slice::from_ref(image), metadata, backend)
}

/// Write an acquisition series to a NIfTI-1 dataset.
///
/// Every volume must share one spatial grid — shape, origin, spacing, and
/// direction — because a NIfTI series has exactly one sform. The grid is taken
/// from the first volume and the rest are validated against it, so a caller that
/// assembled volumes from different images fails here rather than writing a file
/// whose geometry silently applies to only some of its content.
///
/// A one-volume series writes as an ordinary rank-3 file, byte-identical to
/// [`write_nifti`]; more volumes raise the header to rank 4 with the count in
/// `dim[4]`.
///
/// # Errors
///
/// Returns an error when `volumes` is empty, when any volume's grid differs from
/// the first, when the shape or volume count exceeds the header's capacity, or
/// when writing fails.
pub fn write_nifti_series<B, P>(path: P, volumes: &[Image<f32, B, 3>], backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    write_nifti_series_with_metadata(path, volumes, &NiftiMetadata::default(), backend)
}

/// Write an acquisition series to a NIfTI-2 dataset.
///
/// The NIfTI-2 counterpart of [`write_nifti_series`], with the same grid
/// agreement requirement and rank selection.
///
/// # Errors
///
/// Returns an error under the same conditions as [`write_nifti_series`].
pub fn write_nifti2_series<B, P>(path: P, volumes: &[Image<f32, B, 3>], backend: &B) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    write_nifti_series_with_metadata(
        path,
        volumes,
        &NiftiMetadata::for_version(NiftiVersion::Two),
        backend,
    )
}

/// Write an acquisition series with the header fields in `metadata`, as
/// `metadata.version`.
///
/// The inverse of [`crate::read_nifti_series_with_metadata`], with the grid
/// agreement requirement of [`write_nifti_series`]. A source of rank five or
/// more keeps its non-spatial extents `dim[4..=7]` when their product is the
/// number of volumes.
///
/// # Errors
///
/// As [`write_nifti_series`], and when a metadata field does not fit the
/// version.
pub fn write_nifti_series_with_metadata<B, P>(
    path: P,
    volumes: &[Image<f32, B, 3>],
    metadata: &NiftiMetadata,
    backend: &B,
) -> Result<()>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    P: AsRef<Path>,
{
    let Some((first, rest)) = volumes.split_first() else {
        anyhow::bail!("write_nifti_series: a series requires at least one volume");
    };

    let shape = first.shape();
    let origin = first.origin();
    let spacing = first.spacing();
    let direction = direction_row_major(first.direction());

    for (index, volume) in rest.iter().enumerate() {
        let position = index + 1;
        if volume.shape() != shape {
            anyhow::bail!(
                "write_nifti_series: volume {position} shape {:?} differs from volume 0 {shape:?}; \
                 a NIfTI series has one spatial grid",
                volume.shape()
            );
        }
        if volume.origin() != origin || volume.spacing() != spacing {
            anyhow::bail!(
                "write_nifti_series: volume {position} origin or spacing differs from volume 0; \
                 a NIfTI series has one spatial grid"
            );
        }
        if direction_row_major(volume.direction()) != direction {
            anyhow::bail!(
                "write_nifti_series: volume {position} direction differs from volume 0; \
                 a NIfTI series has one spatial grid"
            );
        }
    }

    let [nz, ny, nx] = shape;
    let expected = checked_voxel_count(nx, ny, nz)?;
    let payloads = volumes
        .iter()
        .map(|volume| volume.data_cow_on(backend))
        .collect::<Result<Vec<_>, _>>()?;
    for (position, payload) in payloads.iter().enumerate() {
        if payload.len() != expected {
            anyhow::bail!(
                "write_nifti_series: volume {position} data len {} != shape product {expected}",
                payload.len()
            );
        }
    }

    let axis = if payloads.len() == 1 {
        HeaderAxis::Volume
    } else {
        HeaderAxis::Acquisition
    };
    let header = build_header(
        HeaderShape {
            dims: HeaderDims { nx, ny, nz },
            volumes: payloads.len(),
            axis,
            datatype: NiftiDatatype::Float32,
        },
        &GridGeometry {
            origin: [origin[0], origin[1], origin[2]],
            spacing: [spacing[0], spacing[1], spacing[2]],
            direction,
        },
        metadata,
        GeometryReading::Convenience,
    )?;

    write_dataset_with(path, &header, |writer| {
        // The acquisition axis is slowest, so volumes serialize back to back in
        // acquisition order, each in the same ZYX-to-XYZ voxel order as a
        // single-volume file.
        for payload in &payloads {
            write_voxels_xyz(writer, payload, shape)?;
        }
        Ok(())
    })
}

/// Serialize one volume from RITK `[Z, Y, X]` order into NIfTI `[X, Y, Z]` file
/// order, x varying fastest.
fn write_voxels_xyz(writer: &mut dyn Write, voxels: &[f32], shape: [usize; 3]) -> Result<()> {
    let [nz, ny, nx] = shape;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                writer.write_all(&voxels[z * ny * nx + y * nx + x].to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn write_dataset_with<P, F>(path: P, header: &NiftiHeader, write_payload: F) -> Result<()>
where
    P: AsRef<Path>,
    F: FnOnce(&mut dyn Write) -> Result<()>,
{
    // Encoding validates every field, so an unrepresentable header fails
    // before the destination is opened.
    let prefix = header.encode_prefix()?;
    let path = path.as_ref();
    if let Some(pair) = crate::pair::Pair::at(path) {
        let bytes = crate::header::pair::split_header(prefix, header.version);
        return pair.write(&bytes, write_payload);
    }
    if is_gzip_path(path) {
        let file = File::create(path)?;
        let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::fast());
        encoder.write_all(&prefix)?;
        write_payload(&mut encoder)?;
        encoder.finish()?;
    } else {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&prefix)?;
        write_payload(&mut writer)?;
        writer.flush()?;
    }
    Ok(())
}

pub(crate) fn is_gzip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
