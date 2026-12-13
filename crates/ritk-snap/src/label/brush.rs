//! Closed brush balls on the acquired [depth, row, column] lattice.
use crate::geometry::length_mm;
use aequitas::systems::si::quantities::Length;
use num_traits::ToPrimitive;

pub(crate) const SPACING_REQUIRED: &str = "Brush needs qualified spacing. Choose a voxel radius.";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BrushRadius {
    Voxels(usize),
    Millimeters(u16),
}

impl Default for BrushRadius {
    fn default() -> Self {
        Self::Voxels(1)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Brush {
    Voxels(usize),
    Physical { radius: Length, pitch: [Length; 3] },
}

impl Brush {
    /// For orthogonal axes every term of Σ(δᵢ sᵢ)² is nonnegative.
    /// Thus |δᵢ| ≤ r/sᵢ. Bound the search conservatively by rounding
    /// up and clipping to the lattice, then test the full squared norm.
    pub(super) fn extents(self, shape: [usize; 3]) -> [usize; 3] {
        match self {
            Self::Voxels(radius) => [radius; 3],
            Self::Physical { radius, pitch } => std::array::from_fn(|i| {
                if shape[i] == 1 {
                    return 0;
                }
                let limit = shape[i] - 1;
                (length_mm(radius) / length_mm(pitch[i]))
                    .ceil()
                    .to_usize()
                    .unwrap_or(limit)
                    .min(limit)
            }),
        }
    }

    #[inline]
    pub(super) fn contains(self, offsets: [usize; 3]) -> bool {
        match self {
            Self::Voxels(radius) => {
                offsets
                    .into_iter()
                    .fold(0usize, |sum, d| sum.saturating_add(d.saturating_mul(d)))
                    <= radius.saturating_mul(radius)
            }
            Self::Physical { radius, pitch } => {
                // Admission bounds offsets to 32 bits, exactly representable
                // in binary64. No tolerance expands the closed boundary.
                let distance_squared = offsets
                    .into_iter()
                    .zip(pitch)
                    .map(|(d, step)| {
                        let offset = u32::try_from(d).expect("qualified lattice bounds");
                        (f64::from(offset) * length_mm(step)).powi(2)
                    })
                    .sum::<f64>();
                distance_squared <= length_mm(radius).powi(2)
            }
        }
    }
}
