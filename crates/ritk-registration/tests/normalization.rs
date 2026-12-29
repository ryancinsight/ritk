//! Public discriminants are observable by callers casting a mode to an integer.
use ritk_registration::NmiNormalization;

#[test]
fn normalization_codes_preserve_published_mean_and_joint_entropy() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let modes = tracing::info_span!("arrange").in_scope(|| {
        [
            NmiNormalization::MeanEntropy,
            NmiNormalization::JointEntropy,
            NmiNormalization::Unnormalized,
        ]
    });
    // This cast is the downstream operation whose result is part of the API.
    let codes = tracing::info_span!("act").in_scope(|| modes.map(|mode| mode as isize));
    // 0.59.0 assigned 0 and 1. The new raw MI mode takes the next free code.
    tracing::info_span!("assert").in_scope(|| assert_eq!(codes, [0, 1, 2]));
}
