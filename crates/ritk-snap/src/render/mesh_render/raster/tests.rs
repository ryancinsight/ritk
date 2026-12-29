//! Compare conservative row trimming with exhaustive scalar coverage.

use super::trim_row;

#[test]
fn mesh_row_retains_boundary_centers_and_eliminates_empty_groups() {
    let _trace = crate::tests::trace();
    let (slab, diagonal) = tracing::info_span!("arrange").in_scope(|| {
        // The first two edges include 16..=47. The third edge is constant.
        let slab = |x: u32| ((x as f32 - 16.0) / 64.0, (47.0 - x as f32) / 64.0);
        // Here the third coordinate alone crosses zero at x=16.
        let diagonal = |x: u32| (0.5, 0.25 + x as f32 / 64.0);
        (slab, diagonal)
    });
    let (middle, left) =
        tracing::info_span!("act").in_scope(|| (trim_row(0, 64, slab), trim_row(0, 64, diagonal)));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(middle, (16, 48));
    assert_eq!(left, (0, 32));
}

#[test]
fn mesh_row_matches_every_scalar_sample_near_rounded_edges() {
    let _trace = crate::tests::trace();
    let slopes = tracing::info_span!("arrange").in_scope(|| {
        let unit = 1.0_f32 / 32.0;
        let below = unit.next_down();
        let above = unit.next_up();
        [-above, -unit, -below, -0.0, 0.0, below, unit, above]
    });
    // Include partial groups, both orientations and centers where adjacent
    // integers no longer map to distinct floats.
    for start in [0_u32, 3, (1 << 24) - 32, (1 << 31) - 128] {
        for width in [16, 17, 31, 32, 63, 64, 65] {
            let end = start + width;
            for a in slopes {
                for b in slopes {
                    let weights = |x: u32| {
                        let dx = (x as f32 + 0.5) - ((start + width / 2) as f32 + 0.5);
                        (a * dx + 0.25, b * dx + 0.75)
                    };
                    let (lo, hi) = tracing::info_span!("act", start, width, a, b)
                        .in_scope(|| trim_row(start, end, weights));
                    let _assert = tracing::info_span!("assert", lo, hi).entered();
                    assert!(start <= lo && lo <= hi && hi <= end);
                    for x in (start..lo).chain(hi..end) {
                        let (p, q) = weights(x);
                        assert!(p < 0.0 || q < 0.0 || 1.0 - p - q < 0.0, "lost center {x}");
                    }
                }
            }
        }
    }
}
