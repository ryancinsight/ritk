//! `LabelVoting` against `itk::LabelVotingImageFilter` semantics (#1613):
//! the unique most-voted label wins; a shared maximum is undecided, which
//! defaults to one more than the largest input label.

use super::{LabelVoting, LabelVotingError, Vote, VoteCounter, VoteTie};
use ritk_image::test_support::make_image;

type B = coeus_core::SequentialBackend;

#[test]
fn unique_majority_wins_and_ties_are_undecided() {
    let a: &[u32] = &[1, 1, 0, 2];
    let b: &[u32] = &[1, 2, 0, 3];
    let c: &[u32] = &[2, 3, 4, 2];
    // Voxel 1 is a three-way tie, voxel 3 a two-of-three majority.
    let out = LabelVoting::new().apply_labels(&[a, b, c]).expect("valid");
    assert_eq!(out, vec![1, 5, 0, 2], "undecided = max label 4 + 1");
}

#[test]
fn two_raters_disagreeing_are_undecided() {
    let out = LabelVoting::new()
        .apply_labels(&[&[0, 3], &[0, 1]])
        .expect("valid");
    assert_eq!(out, vec![0, 4]);
}

#[test]
fn explicit_undecided_label_is_used() {
    let out = LabelVoting::new()
        .with_label_for_undecided_pixels(255)
        .apply_labels(&[&[1], &[2]])
        .expect("valid");
    assert_eq!(out, vec![255]);
}

#[test]
fn smallest_label_policy_breaks_ties_downward() {
    let vote = VoteCounter::new().vote([3, 1, 3, 1, 2]);
    assert_eq!(
        vote,
        Vote {
            label: 1,
            votes: 2,
            unique: false
        }
    );
    assert_eq!(vote.resolve(VoteTie::SmallestLabel), 1);
    assert_eq!(vote.resolve(VoteTie::Undecided(9)), 9);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert_eq!(
        LabelVoting::new().apply_labels(&[]),
        Err(LabelVotingError::NoInputs)
    );
    assert_eq!(
        LabelVoting::new().apply_labels(&[&[1, 2], &[1]]),
        Err(LabelVotingError::ShapeMismatch { input: 1 })
    );
    assert_eq!(
        LabelVoting::new().apply_labels(&[&[u32::MAX], &[0]]),
        Err(LabelVotingError::NoUndecidedLabel)
    );
}

#[test]
fn images_are_rounded_and_keep_input_zero_grid() {
    let a = make_image::<f32, B, 3>(vec![1.0, 2.2, 0.0, 0.0], [1, 2, 2]);
    let b = make_image::<f32, B, 3>(vec![0.9, 1.0, 0.0, 3.0], [1, 2, 2]);
    let c = make_image::<f32, B, 3>(vec![2.0, 2.0, 0.0, 3.0], [1, 2, 2]);
    let out = LabelVoting::new().apply(&[&a, &b, &c]).expect("valid");
    assert_eq!(out.shape(), [1, 2, 2]);
    assert_eq!(out.origin(), a.origin());
    assert_eq!(
        out.data().to_vec().expect("host tensor"),
        vec![1.0, 2.0, 0.0, 3.0]
    );
    let d = make_image::<f32, B, 3>(vec![0.0; 2], [1, 1, 2]);
    assert_eq!(
        LabelVoting::new().apply(&[&a, &d]).map(|_| ()),
        Err(LabelVotingError::ShapeMismatch { input: 1 })
    );
}
