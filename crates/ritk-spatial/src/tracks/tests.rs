use super::*;

#[test]
fn rejects_invalid_indices_and_self_view_matches() {
    assert!(build_tracks(&[], &[(0, 0, 1, 0, 1)], 2).is_empty());

    let view_sizes = [2, 0, 3];
    let matches = [
        // Same-view conflicts.
        (0, 0, 0, 1, 0),
        (2, 1, 2, 1, 0),
        // Out-of-bounds views.
        (3, 0, 0, 0, 0),
        (0, 0, 5, 0, 0),
        // Out-of-bounds keys, including a zero-sized view.
        (0, 2, 2, 0, 0),
        (0, 0, 2, 3, 0),
        (0, 0, 1, 0, 0),
        // Single valid pair across views 0 and 2.
        (0, 1, 2, 2, 7),
    ];

    assert_eq!(
        build_tracks(&view_sizes, &matches, 2),
        vec![vec![(0, 1), (2, 2)]]
    );
    assert!(build_tracks(&view_sizes, &matches, 3).is_empty());
}

#[test]
fn simple_missing_view_chain() {
    let view_sizes = [1, 1, 0, 1, 1];
    let matches = [(0, 0, 1, 0, 5), (1, 0, 3, 0, 4), (3, 0, 4, 0, 6)];

    let tracks = build_tracks(&view_sizes, &matches, 3);
    assert_eq!(tracks, vec![vec![(0, 0), (1, 0), (3, 0), (4, 0)]]);
    assert!(build_tracks(&view_sizes, &matches, 5).is_empty());
}

#[test]
fn outlier_conflicting_bridge_loses_to_cycle_supported_tracks() {
    let view_sizes = [2, 2, 2];
    let matches = [
        // Clean 3-view cycle for track 0 (distance 12).
        (0, 0, 1, 0, 12),
        (1, 0, 2, 0, 12),
        (0, 0, 2, 0, 12),
        // Clean 3-view cycle for track 1 (distance 12).
        (0, 1, 1, 1, 12),
        (1, 1, 2, 1, 12),
        (0, 1, 2, 1, 12),
        // Outlier conflicting bridge with tiny distance and zero cycle support.
        (0, 0, 1, 1, 1),
    ];

    let tracks = build_tracks(&view_sizes, &matches, 2);
    assert_eq!(
        tracks,
        vec![vec![(0, 0), (1, 0), (2, 0)], vec![(0, 1), (1, 1), (2, 1)],]
    );
}

#[test]
fn outlier_conflicting_bridge_between_overlapping_tracks() {
    let view_sizes = [2, 2, 2, 2];
    let matches = [
        // Track A spans views {0, 1, 2}.
        (0, 0, 1, 0, 10),
        (1, 0, 2, 0, 10),
        (0, 0, 2, 0, 10),
        // Track B spans views {1, 2, 3}.
        (1, 1, 2, 1, 10),
        (2, 1, 3, 1, 10),
        (1, 1, 3, 1, 10),
        // Outlier bridge links Track A (view 0) to Track B (view 3), which would
        // collide on shared views 1 and 2 if merged.
        (0, 0, 3, 1, 1),
    ];

    let tracks = build_tracks(&view_sizes, &matches, 3);
    assert_eq!(
        tracks,
        vec![vec![(0, 0), (1, 0), (2, 0)], vec![(1, 1), (2, 1), (3, 1)],]
    );
}

#[test]
fn prioritizes_reciprocal_and_smaller_distance_without_cycles() {
    let view_sizes = [2, 2];
    let matches = [
        // Same edge in both directions: min distance should be kept and marked bidirectional.
        (0, 0, 1, 0, 20),
        (1, 0, 0, 0, 9),
        // Competing larger-distance one-way edge sharing (0, 0).
        (0, 0, 1, 1, 15),
    ];
    assert_eq!(
        build_tracks(&view_sizes, &matches, 2),
        vec![vec![(0, 0), (1, 0)]]
    );

    // Equal distance: bidirectional duplicate beats one-way edge.
    let tie_matches = [(0, 0, 1, 1, 10), (0, 0, 1, 0, 10), (1, 0, 0, 0, 10)];
    assert_eq!(
        build_tracks(&view_sizes, &tie_matches, 2),
        vec![vec![(0, 0), (1, 0)]]
    );
}

#[test]
fn deterministic_across_input_permutations_and_edge_flips() {
    let view_sizes = [3, 3, 3, 3];
    let base = vec![
        (0, 0, 1, 0, 8),
        (1, 0, 2, 0, 9),
        (0, 0, 2, 0, 10),
        (0, 1, 1, 1, 7),
        (1, 1, 2, 1, 11),
        (2, 1, 3, 1, 6),
        (0, 0, 1, 1, 2),
        (1, 2, 3, 2, 5),
        (0, 2, 3, 2, 4),
        (0, 2, 1, 2, 5),
    ];

    let mut flipped_reversed: Vec<_> = base
        .iter()
        .rev()
        .map(|&(va, ka, vb, kb, d)| (vb, kb, va, ka, d))
        .collect();
    flipped_reversed.rotate_left(3);

    let expected = build_tracks(&view_sizes, &base, 2);
    let actual = build_tracks(&view_sizes, &flipped_reversed, 2);
    assert_eq!(expected, actual);
}

#[test]
fn sparse_view_set_over_256_views_handles_missing_chain_and_conflict() {
    let mut view_sizes = vec![0usize; 300];
    view_sizes[0] = 2;
    view_sizes[100] = 2;
    view_sizes[260] = 2;
    view_sizes[299] = 2;

    let matches = [
        // Chain across > 256 views skipping empty intermediate views.
        (0, 0, 100, 0, 8),
        (100, 0, 260, 0, 8),
        (0, 0, 260, 0, 9),
        (260, 0, 299, 0, 7),
        // Separate track occupying view 260 key 1.
        (0, 1, 100, 1, 8),
        (100, 1, 260, 1, 8),
        (0, 1, 260, 1, 9),
        // Conflicting outlier bridge attempting to merge view 260 keys 0 and 1.
        (0, 0, 260, 1, 1),
    ];

    let tracks = build_tracks(&view_sizes, &matches, 3);
    assert_eq!(
        tracks,
        vec![
            vec![(0, 0), (100, 0), (260, 0), (299, 0)],
            vec![(0, 1), (100, 1), (260, 1)],
        ]
    );
}

#[test]
fn large_run_scales_and_preserves_invariants() {
    let num_views = 140usize;
    let feats_per_view = 120usize;
    let radius = 4usize;
    let view_sizes = vec![feats_per_view; num_views];
    let mut matches = Vec::new();

    for v in 0..num_views {
        for offset in 1..=radius {
            let nb = v + offset;
            if nb >= num_views {
                break;
            }
            for k in 0..feats_per_view {
                matches.push((v, k, nb, k, 6 + offset as u32));
            }
        }
        // Inject conflicting outlier bridges across neighboring views.
        if v + 1 < num_views {
            for k in (0..feats_per_view).step_by(10) {
                let other = (k + 1) % feats_per_view;
                matches.push((v, k, v + 1, other, 1));
            }
        }
    }

    let tracks = build_tracks(&view_sizes, &matches, 3);
    assert_eq!(tracks.len(), feats_per_view);
    for (expected_key, track) in tracks.iter().enumerate() {
        assert_eq!(track.len(), num_views);
        let mut prev_view = None;
        for &(view, key) in track {
            assert!(view < num_views);
            assert!(key < view_sizes[view]);
            assert_eq!(key, expected_key);
            if let Some(pv) = prev_view {
                assert!(view > pv);
            }
            prev_view = Some(view);
        }
    }
}
