//! Caller-selected admission, fill and pixel padding policy for scalar
//! DICOM reconstruction (#1570).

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

/// Value written into reconstructed voxels that no acquired plane covers.
///
/// They are marked in the decoded padding mask, so a consumer that needs to
/// tell fill from tissue can still do so. [`PixelPaddingPolicy::Fill`] takes
/// the same values for stored pixel padding.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum OutOfFieldFill {
    /// The modality's air value, [`ritk_dicom::modality_air`]: −1000 HU for
    /// CT and 0 otherwise.
    #[default]
    ModalityAir,
    /// A Hounsfield value. Only CT series are calibrated in HU, so any other
    /// modality is rejected with [`HounsfieldFillError`].
    Hounsfield(StandardHu),
    /// A value in the decoded series' calibrated units.
    Value(f32),
}

impl OutOfFieldFill {
    /// The calibrated sample written for a series of `modality`.
    ///
    /// # Errors
    ///
    /// [`HounsfieldFillError`] when a [`Self::Hounsfield`] fill is asked for
    /// a series that is not CT.
    pub fn value_for(self, modality: Option<&str>) -> Result<f32, HounsfieldFillError> {
        match self {
            Self::ModalityAir => Ok(ritk_dicom::modality_air(modality)),
            Self::Hounsfield(hu) if modality == Some("CT") => Ok(hu.into_hu() as f32),
            Self::Hounsfield(_) => Err(HounsfieldFillError {
                modality: modality.map(str::to_owned),
            }),
            Self::Value(value) => Ok(value),
        }
    }
}

/// A Hounsfield fill was asked for a series whose samples are not in HU.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("a Hounsfield fill applies only to CT, not to modality {modality:?}")]
pub struct HounsfieldFillError {
    /// The series' Modality (0008,0060), if present.
    pub modality: Option<String>,
}

/// Value of the samples that Pixel Padding Value (0028,0120) and Pixel
/// Padding Range Limit (0028,0121) mark.
///
/// PS3.3 C.7.5.1.1.2 defines padding in the stored domain, before the
/// Modality LUT, so that rendering and dynamic-range statistics can leave it
/// out; it asks receivers to substitute nothing. GDCM/ITK (SimpleITK
/// `ImageSeriesReader`) and pydicom `apply_modality_lut` rescale padding like
/// every other sample, so [`Self::Calibrated`] is the default. Padding stays
/// marked in the decoded padding mask under either policy.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum PixelPaddingPolicy {
    /// Keep the Modality LUT output of the stored padding sample, for example
    /// −2048 for a padding value of −1024 rescaled by intercept −1024.
    #[default]
    Calibrated,
    /// Replace padding with a fill, for example the modality's air.
    Fill(OutOfFieldFill),
}

impl PixelPaddingPolicy {
    /// The value written into padding of a series of `modality`, or `None`
    /// to keep the calibrated sample.
    ///
    /// # Errors
    ///
    /// The errors of [`OutOfFieldFill::value_for`].
    pub fn value_for(self, modality: Option<&str>) -> Result<Option<f32>, HounsfieldFillError> {
        match self {
            Self::Calibrated => Ok(None),
            Self::Fill(fill) => fill.value_for(modality).map(Some),
        }
    }
}

/// Admission, fill and pixel padding policy for reconstructing a scalar
/// series. The trajectory policy applies to CT stacks only.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct CtStackPolicy {
    /// Which acquired trajectories are admitted.
    pub trajectory: CtTrajectoryPolicy,
    /// Value of reconstructed voxels outside every acquired plane.
    pub fill: OutOfFieldFill,
    /// Value of stored pixel padding samples.
    pub padding: PixelPaddingPolicy,
}

impl CtStackPolicy {
    /// Combine a trajectory policy with an out-of-field fill. Stored padding
    /// keeps its calibrated value; see [`Self::with_padding`].
    #[must_use]
    pub const fn new(trajectory: CtTrajectoryPolicy, fill: OutOfFieldFill) -> Self {
        Self {
            trajectory,
            fill,
            padding: PixelPaddingPolicy::Calibrated,
        }
    }

    /// Replace the stored pixel padding policy.
    #[must_use]
    pub const fn with_padding(self, padding: PixelPaddingPolicy) -> Self {
        Self { padding, ..self }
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
