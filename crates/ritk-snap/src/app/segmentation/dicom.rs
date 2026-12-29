//! Match SEG frames by patient position, including omitted empty planes.
//! DICOM PS3.3 C.7.6.2.1.1 gives the first direction for increasing
//! column and the second for increasing row. PixelSpacing lists row first.

use super::grid::Grid;
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};
use eunomia::convert::IntegerTarget;
use ritk_annotation::LabelImage;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) fn read(path: &Path, volume: &LoadedVolume) -> Result<LabelImage> {
    let grid = Grid::new(volume)?;
    let seg = volume
        .metadata
        .as_ref()
        .context("missing image frame of reference")?
        .read_segmentation(path)?;
    let [depth, rows, cols] = volume.shape;
    ensure!(
        [seg.rows, seg.cols] == [rows, cols],
        "SEG geometry mismatch in shape"
    );
    let [dy, dx] = seg
        .pixel_spacing
        .context("missing SEG pixel spacing geometry")?;
    let [a, b, c, d, e, f] = seg
        .image_orientation
        .context("missing SEG orientation geometry")?;
    let x = [a, b, c];
    let y = [d, e, f];
    grid.axis(2, x, dx)?;
    grid.axis(1, y, dy)?;
    let normal = [b * f - c * e, c * d - a * f, a * e - b * d];
    let norm = normal.iter().map(|n| n * n).sum::<f64>().sqrt();
    ensure!(norm.is_finite() && norm > 0.0, "degenerate SEG geometry");
    let unit = normal.map(|v| v * norm.recip());
    let mut planes = BTreeMap::<usize, (f64, f64)>::new();
    let mut occupied = BTreeSet::new();
    ensure!(
        seg.image_position_per_frame.len() == seg.n_frames
            && seg.frame_segment_numbers.len() == seg.n_frames,
        "incomplete SEG frame geometry"
    );
    for (position, &segment) in seg
        .image_position_per_frame
        .iter()
        .zip(&seg.frame_segment_numbers)
    {
        let origin = position.context("missing SEG frame geometry")?;
        let z = grid.affine.patient_to_voxel(origin)[0].round();
        let index = usize::try_from_rounded(z)
            .ok()
            .filter(|i| *i < depth)
            .context("SEG geometry outside image")?;
        ensure!(
            occupied.insert((segment, index)),
            "duplicate SEG geometry within a segment"
        );
        for row in [0.0, grid.extent(1)?] {
            for col in [0.0, grid.extent(2)?] {
                let patient =
                    std::array::from_fn(|i| origin[i] + row * dy * y[i] + col * dx * x[i]);
                grid.point([z, row, col], patient)?;
            }
        }
        let s = origin[0] * unit[0] + origin[1] * unit[1] + origin[2] * unit[2];
        ensure!(s.is_finite(), "nonfinite SEG geometry");
        let range = planes.entry(index).or_insert((s, s));
        range.0 = range.0.min(s);
        range.1 = range.1.max(s);
    }

    // The I/O converter projects onto the unit normal and coalesces
    // positions within 1e-4 mm of a bin's first projection. Prove that its
    // compact planes correspond one-to-one to the actual image indices.
    // Thickness describes a slab, not the distance between frame origins.
    const BIN_MM: f64 = 1e-4;
    let mut order: Vec<_> = planes.into_iter().collect();
    order.sort_by(|(_, a), (_, b)| a.0.total_cmp(&b.0));
    let mut previous = None;
    for &(_, (first, last)) in &order {
        ensure!(
            last - first <= BIN_MM && previous.is_none_or(|p| first - p > BIN_MM),
            "ambiguous SEG plane geometry"
        );
        previous = Some(last);
    }
    let map = ritk_io::dicom_seg_to_label_map(&seg)?;
    ensure!(
        map.shape.0 == [order.len(), rows, cols],
        "SEG plane geometry mismatch"
    );
    if order.iter().map(|(index, _)| *index).eq(0..depth) {
        return Ok(map);
    }
    let area = rows.checked_mul(cols).context("SEG plane overflow")?;
    let mut data = vec![0; area.checked_mul(depth).context("SEG volume overflow")?];
    for ((index, _), plane) in order.into_iter().zip(map.as_slice().chunks_exact(area)) {
        data[index * area..(index + 1) * area].copy_from_slice(plane);
    }
    LabelImage::from_data(volume.shape, data, map.table).map_err(anyhow::Error::msg)
}
