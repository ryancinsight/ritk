use super::args::VesselnessArgs;
use super::*;
use clap::{Args, FromArgMatches};
use ritk_core::rejection::assert_rejects;
use tempfile::tempdir;

// ── Boundary: missing input file returns error ────────────────────────────
#[test]
fn test_filter_missing_input_returns_error() {
    let dir = tempdir().expect("infallible: validated precondition");
    let input = dir.path().join("does_not_exist.nii");
    let output = dir.path().join("out.nii");

    let result = run(default_args(input, output, FilterKind::Gaussian));
    assert_rejects(result, "Failed to read NIfTI file");
}

/// Each Sato flag reaches its own parameter.
#[test]
fn sato_flags_select_the_line_measure() {
    use ritk_filter::vesselness::LineMeasure;

    let measure = |flags: &[&str]| {
        let command = VesselnessArgs::augment_args(clap::Command::new("filter"));
        let matches = command
            .try_get_matches_from(["filter"].iter().chain(flags))
            .expect("valid flags");
        VesselnessArgs::from_arg_matches(&matches)
            .expect("parsed flags")
            .line_measure()
    };
    let gaussian = |alpha1, alpha2| LineMeasure::Gaussian { alpha1, alpha2 };
    assert_eq!(measure(&[]).expect("defaults"), LineMeasure::default());
    assert_eq!(
        measure(&["--alpha", "0.75", "--alpha2", "3"]).expect("two tolerances"),
        gaussian(0.75, 3.0)
    );
    assert_eq!(
        measure(&["--generalized-line", "0.5,1,0.25"]).expect("three values"),
        LineMeasure::Generalized {
            gamma23: 0.5,
            gamma12: 1.0,
            alpha: 0.25
        }
    );
    assert_rejects(
        measure(&["--generalized-line", "0.5,1"]),
        "--generalized-line takes three values",
    );
}
