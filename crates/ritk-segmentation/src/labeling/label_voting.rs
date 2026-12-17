//! Majority-vote label fusion, matching `itk::LabelVotingImageFilter`
//! (SimpleITK `LabelVoting`).
//!
//! # Mathematical Specification
//!
//! Given `K` label maps `d_k ∈ ℕ^N`, the vote count of label `ℓ` at voxel `n`
//! is `c_ℓ(n) = |{k : d_k(n) = ℓ}|`. The output is the unique label with the
//! largest count. When two or more labels share the largest count the voxel is
//! *undecided* and receives `LabelForUndecidedPixels`, which ITK defaults to
//! one more than the largest label in any input
//! (`BeforeThreadedGenerateData`: `ComputeMaximumInputValue() + 1`).
//!
//! [`VoteCounter`] is the one vote counter in ritk: it serves this filter,
//! the consensus seed of [`multi_label_staple`](crate::multi_label_staple)
//! (ITK `InitializeConfusionMatrixArrayFromVoting`, ties → undecided) and
//! `ritk_registration`'s atlas `majority_vote` (ties → smallest label, #1613).
//!
//! # Complexity
//!
//! O(N · K · U) time for `U ≤ K` distinct labels at a voxel, O(K) scratch.

use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};

/// One voxel's vote outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vote {
    /// The label with the most votes; on a tie, the smallest such label.
    pub label: u32,
    /// Number of votes `label` received.
    pub votes: u32,
    /// Whether `label` is the only label with `votes` votes.
    pub unique: bool,
}

/// How a voxel whose largest vote count is shared is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoteTie {
    /// Write this label, as ITK `LabelForUndecidedPixels`.
    Undecided(u32),
    /// Write the smallest tied label.
    SmallestLabel,
}

impl Vote {
    /// The output label under `tie`.
    #[must_use]
    pub fn resolve(self, tie: VoteTie) -> u32 {
        match tie {
            VoteTie::Undecided(undecided) if !self.unique => undecided,
            _ => self.label,
        }
    }
}

/// Reusable per-voxel vote counter (scratch holds `(label, count)` pairs).
#[derive(Debug, Default)]
pub struct VoteCounter {
    counts: Vec<(u32, u32)>,
}

impl VoteCounter {
    /// Create an empty counter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Count `labels` (one per rater) and return the outcome.
    ///
    /// # Panics
    ///
    /// Panics when `labels` is empty.
    pub fn vote(&mut self, labels: impl IntoIterator<Item = u32>) -> Vote {
        self.counts.clear();
        for label in labels {
            match self.counts.iter_mut().find(|(l, _)| *l == label) {
                Some((_, count)) => *count += 1,
                None => self.counts.push((label, 1)),
            }
        }
        let mut best: Option<Vote> = None;
        for &(label, votes) in &self.counts {
            best = Some(match best {
                None => Vote {
                    label,
                    votes,
                    unique: true,
                },
                Some(b) if votes > b.votes => Vote {
                    label,
                    votes,
                    unique: true,
                },
                Some(b) if votes == b.votes => Vote {
                    label: b.label.min(label),
                    votes,
                    unique: false,
                },
                Some(b) => b,
            });
        }
        best.expect("VoteCounter::vote requires at least one rater")
    }
}

/// Failure modes of [`LabelVoting`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelVotingError {
    /// No input label map was supplied.
    NoInputs,
    /// Input `input` has a different voxel count or shape than input 0.
    ShapeMismatch {
        /// Index of the offending input.
        input: usize,
    },
    /// The default undecided label `max + 1` does not fit `u32`.
    NoUndecidedLabel,
}

impl std::fmt::Display for LabelVotingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoInputs => write!(f, "label voting requires at least one input"),
            Self::ShapeMismatch { input } => {
                write!(
                    f,
                    "label voting input {input} differs in shape from input 0"
                )
            }
            Self::NoUndecidedLabel => {
                write!(
                    f,
                    "label voting: max label + 1 overflows u32; set an undecided label"
                )
            }
        }
    }
}

impl std::error::Error for LabelVotingError {}

/// `itk::LabelVotingImageFilter`: per-voxel majority vote over label maps,
/// with ties written as the undecided label.
#[derive(Debug, Clone, Copy, Default)]
pub struct LabelVoting {
    label_for_undecided_pixels: Option<u32>,
}

impl LabelVoting {
    /// Create the filter with ITK's default undecided label (max label + 1).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set ITK `LabelForUndecidedPixels`.
    #[must_use]
    pub fn with_label_for_undecided_pixels(mut self, label: u32) -> Self {
        self.label_for_undecided_pixels = Some(label);
        self
    }

    /// Fuse flat label maps of equal length.
    ///
    /// # Errors
    ///
    /// [`LabelVotingError::NoInputs`] for no inputs,
    /// [`LabelVotingError::ShapeMismatch`] for unequal lengths and
    /// [`LabelVotingError::NoUndecidedLabel`] when the default undecided label
    /// overflows.
    pub fn apply_labels(&self, inputs: &[&[u32]]) -> Result<Vec<u32>, LabelVotingError> {
        let first = inputs.first().ok_or(LabelVotingError::NoInputs)?;
        if let Some(input) = inputs.iter().position(|l| l.len() != first.len()) {
            return Err(LabelVotingError::ShapeMismatch { input });
        }
        let undecided = match self.label_for_undecided_pixels {
            Some(label) => label,
            None => inputs
                .iter()
                .flat_map(|l| l.iter().copied())
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(LabelVotingError::NoUndecidedLabel)?,
        };
        let tie = VoteTie::Undecided(undecided);
        let mut counter = VoteCounter::new();
        Ok((0..first.len())
            .map(|v| counter.vote(inputs.iter().map(|l| l[v])).resolve(tie))
            .collect())
    }

    /// Fuse label images; voxel values are rounded to non-negative integer
    /// labels. Spatial metadata is inherited from `images[0]`. Labels above
    /// 2^24 are not exactly representable in the `f32` output.
    ///
    /// # Errors
    ///
    /// As [`LabelVoting::apply_labels`]; images must share one shape.
    pub fn apply<B: Backend>(
        &self,
        images: &[&Image<f32, B, 3>],
    ) -> Result<Image<f32, B, 3>, LabelVotingError> {
        let first = *images.first().ok_or(LabelVotingError::NoInputs)?;
        let dims = first.shape();
        let n = dims.iter().product::<usize>();
        // One rater-major buffer: rater k occupies `[k * n, (k + 1) * n)`.
        let mut labels = Vec::with_capacity(n * images.len());
        for (input, image) in images.iter().enumerate() {
            let (values, shape) = extract_vec_infallible(*image);
            if shape != dims {
                return Err(LabelVotingError::ShapeMismatch { input });
            }
            labels.extend(values.iter().map(|v| v.round().max(0.0) as u32));
        }
        let views: Vec<&[u32]> = if n == 0 {
            vec![&[]; images.len()]
        } else {
            labels.chunks(n).collect()
        };
        let fused = self.apply_labels(&views)?;
        Ok(rebuild(
            fused.into_iter().map(|l| l as f32).collect(),
            dims,
            first,
        ))
    }
}

#[cfg(test)]
#[path = "tests_label_voting.rs"]
mod tests;
