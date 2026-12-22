//! Majority voting label fusion (baseline).

use ritk_segmentation::labeling::{VoteCounter, VoteTie};

use crate::error::RegistrationError;

use super::{validate_atlas_labels, LabelFusionResult};

/// Majority voting label fusion (baseline).
///
/// For each voxel the output label is the mode of the labels across all
/// atlases. Ties are broken by selecting the smallest label value.
/// Confidence is the fraction of atlases voting for the winning label.
///
/// Votes are counted by `ritk_segmentation`'s [`VoteCounter`], the counter
/// behind its `LabelVoting` filter (#1613). `LabelVoting` follows
/// `itk::LabelVotingImageFilter` and writes ties as an undecided label;
/// atlas fusion keeps the smallest tied label so every voxel gets a real
/// atlas label.
///
/// # Errors
///
/// - [`RegistrationError::InvalidConfiguration`] if `atlas_labels` is empty.
/// - [`RegistrationError::DimensionMismatch`] if any atlas label map length
///   differs from `dims[0] * dims[1] * dims[2]`.
pub fn majority_vote(
    atlas_labels: &[&[u32]],
    dims: [usize; 3],
) -> Result<LabelFusionResult, RegistrationError> {
    let n_atlases = atlas_labels.len();
    let [nz, ny, nx] = dims;
    let n_voxels = nz * ny * nx;
    validate_atlas_labels(atlas_labels, n_voxels)?;

    let mut labels = vec![0u32; n_voxels];
    let mut confidence = vec![0.0f32; n_voxels];
    let mut counter = VoteCounter::new();
    for v in 0..n_voxels {
        let vote = counter.vote(atlas_labels.iter().map(|label_map| label_map[v]));
        labels[v] = vote.resolve(VoteTie::SmallestLabel);
        confidence[v] = vote.votes as f32 / n_atlases as f32;
    }

    Ok(LabelFusionResult { labels, confidence })
}
