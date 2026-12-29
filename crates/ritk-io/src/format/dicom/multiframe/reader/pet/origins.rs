//! Frame origins, retained only when the qualified volume affine is lossy.

use anyhow::{Context, Result};
use ritk_dicom::{tags, DicomTag as Tag};
use ritk_spatial::{Direction, Point, Spacing};

use super::super::{
    frame_source::{FrameAddress, FrameSource},
    volume::MultiFrameVolume,
};
use super::EnhancedPetVolume;
use crate::format::dicom::multiframe::pet_dimensions::{items, one_item, PER_FRAME, SHARED};

#[derive(Debug, PartialEq)]
pub(super) enum FrameOrigins {
    Affine,
    Measured(Vec<[f64; 3]>),
}

/// Match the storage convention (depth, row, column). DICOM frame indices
/// fit in u32, so their conversion to binary64 is exact.
pub(super) fn nominal(
    origin: &Point<3>,
    spacing: &Spacing<3>,
    direction: &Direction<3>,
    depth: usize,
) -> Option<[f64; 3]> {
    let offset = f64::from(u32::try_from(depth).ok()?) * spacing.to_array()[0];
    let axes = direction.to_column_major();
    let first = origin.to_array();
    Some(std::array::from_fn(|i| first[i] + offset * axes[i]))
}

/// Qualification already established an unambiguous, finite DS triple.
/// Parse directly in mm: converting through the SI length and back may
/// move the last bit of a coordinate across a downstream comparison bound.
fn measured(source: &FrameSource<'_>, local: usize) -> Option<[f64; 3]> {
    let frame = items(source.obj, PER_FRAME)?.get(local)?;
    let position = Tag::new(0x20, 0x9113);
    let item =
        one_item(frame, position).or_else(|| one_item(one_item(source.obj, SHARED)?, position))?;
    let value = item.get(tags::IMAGE_POSITION_PATIENT)?.to_str().ok()?;
    let mut components = value.split('\\').map(|x| x.trim().parse().ok());
    Some([
        components.next()??,
        components.next()??,
        components.next()??,
    ])
}

impl FrameOrigins {
    /// The i-th address decoded the i-th plane. Until the first mismatch
    /// the affine reproduces that entire prefix exactly. Recreate it once
    /// on mismatch, then append the remaining measured coordinates.
    pub(super) fn retain(
        sources: &[FrameSource<'_>],
        frames: &[FrameAddress],
        volume: &MultiFrameVolume,
        remaining: &mut usize,
    ) -> Result<Self> {
        let affine = |k| {
            nominal(&volume.origin, &volume.spacing, &volume.direction, k)
                .context("Enhanced PET depth exceeds DICOM frame range")
        };
        let mut positions = Vec::new();
        for (k, address) in frames.iter().enumerate() {
            let point = measured(&sources[address.source], address.local)
                .context("Missing qualified Enhanced PET frame origin")?;
            if positions.is_empty() {
                if affine(k)?.map(f64::to_bits) == point.map(f64::to_bits) {
                    continue;
                }
                *remaining = frames
                    .len()
                    .checked_mul(size_of::<[f64; 3]>())
                    .and_then(|bytes| remaining.checked_sub(bytes))
                    .context("Enhanced PET frame origins exceed decoded-byte budget")?;
                positions.try_reserve_exact(frames.len())?;
                for prior in 0..k {
                    positions.push(affine(prior)?);
                }
            }
            positions.push(point);
        }
        Ok(if positions.is_empty() {
            Self::Affine
        } else {
            Self::Measured(positions)
        })
    }

    pub(super) fn at(&self, volume: &EnhancedPetVolume, depth: usize) -> Option<[f64; 3]> {
        if depth >= volume.shape[0] {
            return None;
        }
        match self {
            Self::Affine => nominal(&volume.origin, &volume.spacing, &volume.direction, depth),
            Self::Measured(positions) => positions.get(depth).copied(),
        }
    }
}
