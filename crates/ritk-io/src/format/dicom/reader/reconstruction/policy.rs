//! Caller-selected admission and fill policy for CT stack reconstruction (#1570).

use aequitas::systems::ct::StandardHu;
use aequitas::systems::si::quantities::Length;
use aequitas::systems::si::units::Millimeter;
use anyhow::{bail, Result};

use super::stack::CtStackGeometry;
use super::DicomReadMetadata;

/// How reconstruction admits a CT stack whose plane origins leave the slice
/// normal through the first origin (gantry tilt, shear or table drift).
///
/// Both policies reconstruct the same way: every acquired plane is resampled
/// at its own measured in-plane offset (bilinear) onto one orthogonal grid in
/// the acquired basis that covers every plane, and depth is interpolated
/// linearly along the normal between the measured plane depths. They differ
/// only in which stacks they admit.
///
/// kwavers interpolated trilinearly in the sheared index space instead, which
/// blends the two neighbouring planes at points displaced along the
/// trajectory. Blending along the normal uses the in-plane points nearest the
/// output voxel. Both agree on every acquired plane and on unsheared stacks.
///
/// The decoded grid keeps the acquired in-plane basis and covers the field of
/// view of every plane. `OrientImageFilter` in ritk-filter relabels it into
/// RPI or another target orientation by a signed axis permutation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum CtTrajectoryPolicy {
    /// Project each origin independently. Non-uniform table travel and a
    /// trajectory that is not straight are admitted and resampled exactly.
    #[default]
    Project,
    /// Admit only stacks whose origins all lie within `tolerance` of the
    /// straight trajectory ([`CtStackGeometry::max_trajectory_residual`]);
    /// reject others, which usually indicate motion. `None` uses
    /// [`CtStackGeometry::default_residual_tolerance`].
    ResidualGate {
        /// Largest in-plane distance admitted.
        tolerance: Option<Length>,
    },
}

/// Value written into decoded voxels that hold no data: reconstructed voxels
/// that no acquired plane covers and stored pixel padding (PS3.3 C.7.5.1.1.2).
///
/// Both are marked in the decoded padding mask, so a consumer that needs to
/// tell fill from tissue can still do so. ritk-dicom's `read_series` writes
/// the same default, [`ritk_dicom::modality_air`], into its padding.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum OutOfFieldFill {
    /// The modality's air value, [`ritk_dicom::modality_air`]: −1000 HU for
    /// CT and 0 otherwise.
    #[default]
    ModalityAir,
    /// A Hounsfield value, for CT series.
    Hounsfield(StandardHu),
    /// A value in the decoded series' calibrated units.
    Value(f32),
}

impl OutOfFieldFill {
    /// The calibrated sample written for a series of `modality`.
    #[must_use]
    pub fn value_for(self, modality: Option<&str>) -> f32 {
        match self {
            Self::ModalityAir => ritk_dicom::modality_air(modality),
            Self::Hounsfield(hu) => hu.into_hu() as f32,
            Self::Value(value) => value,
        }
    }
}

/// Admission and fill policy for reconstructing a CT stack.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct CtStackPolicy {
    /// Which acquired trajectories are admitted.
    pub trajectory: CtTrajectoryPolicy,
    /// Value of voxels outside every acquired plane and of stored padding.
    pub fill: OutOfFieldFill,
}

impl CtStackPolicy {
    /// Combine a trajectory policy with a fill.
    #[must_use]
    pub const fn new(trajectory: CtTrajectoryPolicy, fill: OutOfFieldFill) -> Self {
        Self { trajectory, fill }
    }

    /// Reject a CT stack the trajectory policy does not admit.
    pub(super) fn admit(
        &self,
        metadata: &DicomReadMetadata,
        stack: Option<&CtStackGeometry>,
    ) -> Result<()> {
        let CtTrajectoryPolicy::ResidualGate { tolerance } = self.trajectory else {
            return Ok(());
        };
        if metadata.modality.as_deref() != Some("CT") || metadata.slices.len() < 2 {
            return Ok(());
        }
        let Some(stack) = stack else {
            bail!(
                "CT residual gate: the stack geometry cannot be measured; every plane needs \
                 position, orientation and pixel spacing in one shared basis"
            );
        };
        let limit = tolerance.unwrap_or_else(|| stack.default_residual_tolerance());
        let residual = stack.max_trajectory_residual.in_unit::<Millimeter>();
        if residual.is_nan() || residual > limit.in_unit::<Millimeter>() {
            bail!(
                "CT residual gate: plane origins deviate {residual:.4} mm from a straight \
                 acquisition trajectory (limit {:.4} mm); verify motion and geometry or \
                 reconstruct with CtTrajectoryPolicy::Project",
                limit.in_unit::<Millimeter>()
            );
        }
        Ok(())
    }
}
