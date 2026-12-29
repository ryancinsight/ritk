//! NIfTI labels and the active sform or qform come from one byte snapshot.
use super::grid::Grid;
use crate::{geometry::affine::AffineTransform, LoadedVolume};
use anyhow::{ensure, Context, Result};
use eunomia::convert::IntegerTarget;
use ritk_annotation::{LabelImage, LabelTable};
use ritk_codecs::SampleType;
use ritk_nifti::{NiftiDocument, SpatialFormRelation};
use std::path::Path;

pub(crate) fn read(path: &Path, volume: &LoadedVolume) -> Result<LabelImage> {
    let document = NiftiDocument::read(path).context("cannot decode NIfTI labels")?;
    read_document(&document, volume)
}

/// Decode labels from a previously verified byte snapshot on the same grid.
pub(crate) fn read_document(document: &NiftiDocument, volume: &LoadedVolume) -> Result<LabelImage> {
    let grid = Grid::new(volume)?;
    let header = document.header();
    ensure!(
        (header.sform_code > 0 || header.qform_code > 0)
            && header.spatial_forms != SpatialFormRelation::HandednessConflict,
        "NIfTI geometry absent or conflicting"
    );
    let series = document
        .to_stored_series()
        .context("invalid NIfTI geometry or samples")?;
    let [mask] = series.volumes() else {
        anyhow::bail!("expected a single NIfTI segmentation volume");
    };
    ensure!(
        mask.shape() == volume.shape,
        "segmentation geometry mismatch in shape"
    );
    let meta = mask.metadata();
    let spacing = meta.spacing().to_array();
    let direction = meta.direction().to_row_major();
    let affine = AffineTransform::from_parts(meta.origin().to_array(), direction, spacing)?;
    for (axis, step) in spacing.into_iter().enumerate() {
        grid.axis(axis, std::array::from_fn(|i| direction[3 * i + axis]), step)?;
    }
    for z in [0.0, grid.extent(0)?] {
        for y in [0.0, grid.extent(1)?] {
            for x in [0.0, grid.extent(2)?] {
                let voxel = [z, y, x];
                grid.point(voxel, affine.voxel_to_patient(voxel))?;
            }
        }
    }

    // Labels are stored codes, never calibrated signal intensities. In
    // particular a UInt32 ID above 2^24 cannot round-trip through binary32.
    let samples = mask.samples();
    ensure!(
        matches!(
            samples.sample_type(),
            SampleType::U8
                | SampleType::U16
                | SampleType::I16
                | SampleType::I32
                | SampleType::U32
                | SampleType::F32
        ),
        "unsupported NIfTI label type"
    );
    let data = if samples.sample_type() == SampleType::F32 {
        // StoredSeries lends its buffer. Only the floating format needs
        // explicit byte order for extraction. No numeric rescale is used.
        let encoded = samples.encode(ritk_codecs::ByteOrder::LeastSignificantByteFirst)?;
        let (words, tail) = encoded.as_chunks::<4>();
        ensure!(tail.is_empty(), "incomplete NIfTI label word");
        words
            .iter()
            .map(|word| {
                let v = f32::from_le_bytes(*word);
                ensure!(v.is_finite(), "non-finite NIfTI label");
                u32::try_from_rounded(v.max(0.0).round())
                    .ok()
                    .context("NIfTI label out of range")
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..samples.len())
            .map(|i| {
                let id = samples
                    .integer_at(i)
                    .context("unsupported NIfTI label type")?;
                u32::try_from(id).context("NIfTI label out of range")
            })
            .collect::<Result<Vec<_>>>()?
    };
    // No label metadata accompanies the stored codes. The editor fills
    // the table from the actual IDs before creating its first snapshot.
    LabelImage::from_data(volume.shape, data, LabelTable::new()).map_err(anyhow::Error::msg)
}
