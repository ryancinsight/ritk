//! Multi-atlas label fusion algorithms.
//!
//! Implements two algorithms for combining segmentation results from multiple
//! registered atlas label maps into a single consensus segmentation:
//!
//! 1. **Majority Voting** — baseline: the mode of atlas labels at each voxel.
//! 2. **Joint Label Fusion** (JLF) — weighted voting where per-voxel weights
//!    are derived from local patch intensity similarity between warped atlas
//!    images and the target image.
//!
//! # Joint Label Fusion — Mathematical Specification
//!
//! Given N atlas label maps {L₁, ..., Lₙ} registered to target space,
//! corresponding warped atlas intensity images {A₁, ..., Aₙ}, and target
//! image T:
//!
//! For each voxel x with patch P(x) of radius r (a (2r+1)³ cube clipped to
//! image boundaries, |P| voxels):
//!
//! 1. Normalize every patch to zero mean and unit sample variance
//!    ([`PatchNormalization`]), so that errors do not depend on the intensity
//!    scale. A constant patch becomes zero.
//!
//! 2. Build the joint-error matrix M(x) ∈ ℝ^{N×N} from the expected
//!    co-occurrence of errors of atlases i and j, raised to the exponent β:
//!    M_{ij}(x) = (Σ_{q ∈ P(x)} |Aᵢ(q) − T(q)| · |Aⱼ(q) − T(q)| / (|P| − 1))^β
//!
//! 3. Condition it: M_{ii}(x) += α.
//!
//! 4. Solve M w = 1. Clamp negative weights to 0, then normalize:
//!    w = w / Σwᵢ. If the system is singular to working precision, or holds a
//!    value that is not finite, fall back to uniform weights wᵢ = 1/N.
//!
//! 5. Spread the weights: a voxel votes for its whole patch, so the weight of
//!    atlas i at x is the mean over the patch, w̄ᵢ(x) = Σ_{q ∈ P(x)} wᵢ(q) / |P|.
//!
//! 6. Fused label: L(x) = argmax_l Σᵢ w̄ᵢ(x) · \[Lᵢ(x) = l\]
//!    Shares within 10⁻⁶ of the largest are a tie, which goes to the smallest
//!    label value.
//!
//! The off-diagonal entries carry the method: atlases that err in the same
//! voxels share weight, and atlases whose errors fall in different voxels gain
//! it. α, β, the normalization and the divisor |P| − 1 follow
//! `antsJointFusion`, which also defaults to α = 0.1 and β = 2. Dividing by
//! |P| − 1 gives the errors the paper gets from patches of constant norm, and
//! |P| is the size of the clipped patch, so that this also holds at the border.
//!
//! # Differences from the paper
//!
//! - **No patch search.** The paper compares the target patch with the best
//!   match near the co-located atlas patch. Here only the co-located patch is
//!   compared, so a registration error stays in the vote.
//! - **Negative weights become 0**, as in `antsJointFusion`. The paper only asks
//!   the weights to sum to 1, so its weights can be negative.
//!
//! # References
//!
//! - Wang, H., Suh, J. W., Das, S. R., Pluta, J. B., Craige, C. &
//!   Yushkevich, P. A. (2013). Multi-atlas segmentation with joint label
//!   fusion. *IEEE Trans. Pattern Analysis and Machine Intelligence*
//!   35(3):611–623.

mod jlf;
mod mv;
mod solver;
mod vote;

pub use jlf::joint_label_fusion;
pub use mv::majority_vote;

use crate::error::RegistrationError;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// How joint label fusion prepares each patch before comparing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PatchNormalization {
    /// Shift and scale each patch to zero mean and unit sample variance, so that
    /// a difference in brightness or contrast between scans is not an error.
    /// Needs a `patch_radius` of at least 1: one voxel has nothing left once its
    /// mean is removed.
    #[default]
    ZeroMeanUnitVariance,
    /// Compare intensities as they are. `alpha` then has to match their scale: the
    /// joint errors of raw intensities in the hundreds exceed the default so far
    /// that it is lost to rounding, and near-equal atlases get arbitrary weights.
    None,
}

/// Configuration for the Joint Label Fusion algorithm.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelFusionConfig {
    /// Patch radius (voxels) for computing local similarity.
    /// A radius of r yields a (2r+1)³ patch clipped at image boundaries.
    pub patch_radius: usize,
    /// Conditioning term α added to the diagonal of the joint-error matrix.
    /// Larger values pull the weights towards uniform. Must be positive.
    pub alpha: f64,
    /// Exponent β that maps the joint error of a pair of atlases to the
    /// probability that both are wrong. Must be positive.
    pub error_exponent: f64,
    /// Normalization of each patch.
    pub normalization: PatchNormalization,
}

impl Default for LabelFusionConfig {
    /// Default: `patch_radius = 2`, `alpha = 0.1`, `error_exponent = 2`, and
    /// patches of zero mean and unit variance.
    fn default() -> Self {
        Self {
            patch_radius: 2,
            alpha: 0.1,
            error_exponent: 2.0,
            normalization: PatchNormalization::default(),
        }
    }
}

impl LabelFusionConfig {
    /// Check the settings on their own, before any image is prepared for them.
    ///
    /// # Errors
    ///
    /// [`RegistrationError::InvalidConfiguration`] if `alpha` or `error_exponent`
    /// is not positive and finite, or if `patch_radius` is 0 while patches are
    /// normalized.
    pub fn validate(&self) -> Result<(), RegistrationError> {
        for (name, value) in [
            ("alpha", self.alpha),
            ("error_exponent", self.error_exponent),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(RegistrationError::InvalidConfiguration(format!(
                    "{name} must be positive and finite, got {value}"
                )));
            }
        }
        if self.patch_radius == 0 && self.normalization != PatchNormalization::None {
            return Err(RegistrationError::InvalidConfiguration(
                "patch_radius 0 leaves nothing to compare after normalization; \
                 use a radius of at least 1 or PatchNormalization::None"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Result of a label fusion operation.
#[derive(Debug, Clone)]
pub struct LabelFusionResult {
    /// Fused label map (flat `Vec<u32>`, shape `[nz, ny, nx]`).
    pub labels: Vec<u32>,
    /// Per-voxel confidence.
    ///
    /// - For majority voting: fraction of atlases that voted for the winning
    ///   label (range \[1/N, 1\]).
    /// - For JLF: sum of weights assigned to the winning label (range
    ///   \[0, 1\]).
    pub confidence: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Shared validation helpers
// ---------------------------------------------------------------------------

/// Validate that `atlas_labels` is non-empty and every entry has length
/// `n_voxels`.
///
/// # Errors
///
/// - [`RegistrationError::InvalidConfiguration`] if `atlas_labels` is empty.
/// - [`RegistrationError::DimensionMismatch`] if any entry length differs
///   from `n_voxels`.
pub(crate) fn validate_atlas_labels(
    atlas_labels: &[&[u32]],
    n_voxels: usize,
) -> Result<(), RegistrationError> {
    if atlas_labels.is_empty() {
        return Err(RegistrationError::InvalidConfiguration(
            "atlas_labels is empty; at least one atlas is required".into(),
        ));
    }
    for (i, lbl) in atlas_labels.iter().enumerate() {
        if lbl.len() != n_voxels {
            return Err(RegistrationError::DimensionMismatch(format!(
                "atlas_labels[{}] length {} != dims product {}",
                i,
                lbl.len(),
                n_voxels
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests_label_fusion/mod.rs"]
mod tests_label_fusion;
