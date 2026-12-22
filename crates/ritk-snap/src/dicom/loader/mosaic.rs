//! Interpret Siemens MR mosaics without rewriting the source sheet or
//! using acquisition timing to infer spatial tile order.
use crate::{AcquiredPlanes, LoadedVolume};
use anyhow::{Context, Result};
use ritk_io::{DicomSliceMetadata, DicomTag, ScannedDicomSeries, StoredPaddingMask};
use ritk_spatial::Vector3;
use std::sync::Arc;

mod csa;
#[cfg(test)]
mod tests;

pub(super) struct Mosaic {
    marked: bool,
    plan: Option<Plan>,
}

struct Plan {
    count: usize,
    pitch: f64,
    normal: [f64; 3],
}

fn text(slice: &DicomSliceMetadata, group: u16, element: u16) -> Option<&str> {
    slice
        .preservation
        .object
        .get(DicomTag::new(group, element))?
        .value
        .as_text()
        .map(str::trim)
}

fn marked(slice: &DicomSliceMetadata) -> bool {
    text(slice, 8, 8).is_some_and(|value| {
        value
            .split('\\')
            .any(|s| s.trim().eq_ignore_ascii_case("MOSAIC"))
    })
}

pub(super) fn inspect(series: &ScannedDicomSeries) -> Mosaic {
    let slices = &series.metadata.slices;
    let marked = series.metadata.modality.as_deref() == Some("MR") && slices.iter().any(marked);
    let plan = match slices.as_slice() {
        [slice] if marked => Plan::from_slice(slice),
        _ => None,
    };
    Mosaic { marked, plan }
}

impl Plan {
    fn from_slice(slice: &DicomSliceMetadata) -> Option<Self> {
        if text(slice, 0x29, 0x10)? != "SIEMENS CSA HEADER" || slice.exact_pixels.is_some() {
            return None;
        }
        let csa = &slice
            .preservation
            .preserved
            .iter()
            .find(|item| item.tag == DicomTag::new(0x29, 0x1010))?
            .bytes;
        let (count, normal) = csa::geometry(csa)?;
        if !(2..=usize::from(u16::MAX)).contains(&count) {
            return None;
        }
        if let Some(images) = text(slice, 0x19, 0x100a)
            && (text(slice, 0x19, 0x10)? != "SIEMENS MR HEADER"
                || images.parse::<usize>().ok()? != count)
        {
            return None;
        }
        let pitch = text(slice, 0x18, 0x88)?.parse::<f64>().ok()?;
        let orientation = slice.image_orientation_patient?;
        let col = Vector3::new([orientation[0], orientation[1], orientation[2]]);
        let row = Vector3::new([orientation[3], orientation[4], orientation[5]]);
        let encoded = Vector3::new(normal);
        let cross = col.cross(&row);
        if !(pitch.is_finite()
            && pitch > 0.
            && slice.image_position_mm()?.iter().all(|p| p.is_finite())
            && slice
                .pixel_spacing_mm()?
                .iter()
                .all(|p| p.is_finite() && *p > 0.)
            && (col.norm() - 1.).abs() < 1e-3
            && (row.norm() - 1.).abs() < 1e-3
            && col.dot(&row).abs() < 1e-3
            && (encoded.norm() - 1.).abs() < 1e-3
            && (cross.dot(&encoded).abs() - 1.).abs() < 1e-4)
        {
            return None;
        }
        // Siemens can store sagittal tiles along the negative IOP normal.
        let sign = cross.dot(&encoded).signum();
        let normal = cross.normalized()?.to_array().map(|v| v * sign);
        Some(Self {
            count,
            pitch,
            normal,
        })
    }
}

impl Mosaic {
    pub(super) fn process(
        self,
        mut volume: LoadedVolume,
        budget: &ritk_io::DicomReadBudget,
    ) -> Result<LoadedVolume> {
        if !self.marked {
            return Ok(volume);
        }
        volume.acquired_planes = AcquiredPlanes::MosaicPreview;
        let Some(plan) = self.plan else {
            return Ok(volume);
        };
        let [depth, height, width] = volume.shape;
        let side = (plan.count - 1).isqrt() + 1;
        if depth != 1
            || volume.channels != 1
            || width < side
            || height < side
            || !width.is_multiple_of(side)
            || !height.is_multiple_of(side)
            || width.checked_mul(height) != Some(volume.data.len())
        {
            return Ok(volume);
        }
        let rows = height / side;
        let cols = width / side;
        // IPP describes a fictitious large FOV. The center of the first
        // reconstructed slice coincides with the center of that FOV.
        let dr = 0.5 * (height - rows) as f64 * volume.spacing[1];
        let dc = 0.5 * (width - cols) as f64 * volume.spacing[2];
        let mut origin = volume.origin;
        for (i, coord) in origin.iter_mut().enumerate() {
            *coord += dr * volume.direction[i * 3 + 1] + dc * volume.direction[i * 3 + 2];
            if !coord.is_finite()
                || !(*coord + (plan.count - 1) as f64 * plan.pitch * plan.normal[i]).is_finite()
            {
                return Ok(volume);
            }
        }
        let Some(data) = Arc::get_mut(&mut volume.data) else {
            return Ok(volume);
        };
        let padding = untile(data, &volume.padding, rows, cols, side, plan.count, budget)?;
        volume.padding = padding.into_shared();
        volume.origin = origin;
        for (row, n) in volume.direction.chunks_exact_mut(3).zip(plan.normal) {
            row[0] = n;
        }
        volume.spacing[0] = plan.pitch;
        volume.shape = [plan.count, rows, cols];
        volume.acquired_planes = AcquiredPlanes::Mosaic;
        Ok(volume)
    }
}

// Move one horizontal strip at a time, reusing the decoded sheet allocation.
// A second volume is unnecessary, even for a fully populated square.
fn untile(
    data: &mut Vec<f32>,
    source: &StoredPaddingMask,
    rows: usize,
    cols: usize,
    side: usize,
    count: usize,
    budget: &ritk_io::DicomReadBudget,
) -> Result<StoredPaddingMask> {
    let mut strip = Vec::new();
    let width = side * cols;
    let len = rows * cols * count;
    let mut mask = StoredPaddingMask::new(len);
    let strip_size = rows * width;
    let buffers = data
        .len()
        .checked_add(strip_size)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .context("MR mosaic size overflow")?;
    let masks = if source.is_empty() {
        0
    } else {
        source.capacity_bytes() + mask.capacity_bytes()
    };
    budget.checked_decoded_bytes(
        buffers
            .checked_add(masks)
            .context("MR mosaic padding size overflow")?,
    )?;
    strip.try_reserve_exact(strip_size)?;
    for (band, chunk) in data.chunks_exact_mut(strip_size).enumerate() {
        strip.clear();
        strip.extend_from_slice(chunk);
        for tile in 0..side.min(count.saturating_sub(band * side)) {
            for y in 0..rows {
                let from = y * width + tile * cols;
                let to = (tile * rows + y) * cols;
                chunk[to..to + cols].copy_from_slice(&strip[from..from + cols]);
                if !source.is_empty() {
                    for x in 0..cols {
                        if source.is_padding(band * strip_size + from + x) == Some(true) {
                            mask.try_mark(band * strip_size + to + x)?;
                        }
                    }
                }
            }
        }
    }
    data.truncate(len);
    Ok(mask)
}
