//! Slice-addressable native streamline overlays in the loaded volume's voxel grid.
use std::path::Path;

use anyhow::{ensure, Result};

use crate::{render::reslice::sampling::validate_volume, LoadedVolume};

mod input;
mod paint;
mod slices;

type Point = [f32; 3];

#[derive(Debug)]
pub(crate) struct TractOverlay {
    points: Vec<Point>,
    slices: [slices::Index; 3],
    count: usize,
}

impl TractOverlay {
    pub(crate) fn load(path: &Path, volume: &LoadedVolume) -> Result<Self> {
        let affine = validate_volume(volume)?;
        ensure!(
            matches!(volume.measurement_spacing(), Some((_, Some(_))))
                && volume.shape.iter().all(|&n| n <= 1_000_000)
                && !volume.is_registration_preview(),
            "Tracts require a spatially calibrated scalar volume with regular slice spacing"
        );
        let (lines, correction) = input::read(path)?;
        let mut points = Vec::new();
        let mut edges = Vec::new();
        let mut count = 0;
        let shape = volume.shape;
        let bounds = shape.map(|n| n as f32 - 0.5);
        for line in lines {
            let mut previous = None;
            let mut connected = false;
            let start = edges.len();
            for p in line.points() {
                let [x, y, z] = correction.apply([p.x, p.y, p.z]);
                // TRK and MRtrix both return RAS+ millimetres. Viewer world is LPS.
                let point = affine.patient_to_voxel([-x, -y, z]).map(|v| v as f32);
                ensure!(
                    point.iter().all(|v| v.abs() <= 1e7),
                    "Invalid tract coordinate"
                );
                if let Some(a) = previous {
                    if let Some((from, to)) = slices::clip(a, point, [-0.5; 3], bounds) {
                        if !connected || points.last() != Some(&from) {
                            points.push(from);
                        }
                        edges.push(u32::try_from(points.len() - 1)?);
                        points.push(to);
                        connected = true;
                    } else {
                        connected = false;
                    }
                }
                previous = Some(point);
            }
            count += usize::from(edges.len() != start);
        }
        ensure!(
            count > 0,
            "No streamlines intersect this volume. Check the tract and image coordinate systems"
        );
        let slices = slices::build(&points, &edges, shape)?;
        Ok(Self {
            points,
            slices,
            count,
        })
    }

    /// Number of streamlines intersecting the target grid.
    pub(crate) fn streamline_count(&self) -> usize {
        self.count
    }
}

#[cfg(test)]
pub(crate) mod tests;
