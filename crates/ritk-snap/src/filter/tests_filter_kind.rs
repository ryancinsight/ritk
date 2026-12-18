//! Binary-morphology `FilterKind` variants, contour and voting included,
//! carry the shared `Foreground` predicate (#1623).
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::FilterKind;
use ritk_filter::{Connectivity, Foreground, ForegroundValue};

fn binary_variants(foreground: Foreground) -> [FilterKind; 7] {
    [
        FilterKind::BinaryErode {
            radius: 1,
            foreground,
        },
        FilterKind::BinaryDilate {
            radius: 1,
            foreground,
        },
        FilterKind::BinaryClosing {
            radius: 1,
            foreground,
        },
        FilterKind::BinaryOpening {
            radius: 1,
            foreground,
        },
        FilterKind::BinaryFillhole { foreground },
        FilterKind::BinaryContour {
            connectivity: Connectivity::Face6,
            foreground,
        },
        FilterKind::VotingBinary {
            radius: 1,
            birth_threshold: 1,
            survival_threshold: 1,
            foreground,
            background_value: 0.0,
        },
    ]
}

fn foreground_of(kind: &FilterKind) -> Foreground {
    match kind {
        FilterKind::BinaryErode { foreground, .. }
        | FilterKind::BinaryDilate { foreground, .. }
        | FilterKind::BinaryClosing { foreground, .. }
        | FilterKind::BinaryOpening { foreground, .. }
        | FilterKind::BinaryFillhole { foreground }
        | FilterKind::BinaryContour { foreground, .. }
        | FilterKind::VotingBinary { foreground, .. } => *foreground,
        other => panic!("not a binary morphology variant: {other:?}"),
    }
}

/// With `foreground_value: ForegroundValue(1.0)` an 8-bit `255` mask had no
/// foreground voxel, so erosion returned an empty mask. `BINARY_MASK` keeps it.
#[test]
fn binary_mask_default_treats_255_as_foreground() {
    for kind in binary_variants(Foreground::BINARY_MASK) {
        let foreground = foreground_of(&kind);
        assert!(foreground.contains(255.0), "{kind:?}");
        assert!(foreground.contains(1.0), "{kind:?}");
        assert!(!foreground.contains(0.0), "{kind:?}");
    }
}

#[test]
fn binary_variants_round_trip_both_predicates_through_serde() {
    for foreground in [
        Foreground::BINARY_MASK,
        Foreground::Exactly(ForegroundValue(255.0)),
    ] {
        for kind in binary_variants(foreground) {
            let json = serde_json::to_string(&kind).unwrap();
            let back: FilterKind = serde_json::from_str(&json).unwrap();
            assert_eq!(back, kind);
            assert_eq!(foreground_of(&back), foreground);
        }
    }
}
