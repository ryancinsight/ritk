//! Regression tests for the 13-tap causal chamfer halves (#1218), kept apart
//! from `tests.rs` for the 500-line structural limit.

use super::*;

// ── Mixed-sign diagonals (#1218) ──────────────────────────────────────────

/// Brute-force interior distance: for every foreground voxel, the minimum
/// over background voxels of the L∞ (or L1) index offset.
fn brute_force_cdt(fg: &[bool], dims: [usize; 3], chessboard: bool) -> Vec<i32> {
    let [nz, ny, nx] = dims;
    let coords = |i: usize| {
        [
            (i / (ny * nx)) as i32,
            ((i / nx) % ny) as i32,
            (i % nx) as i32,
        ]
    };
    let background: Vec<[i32; 3]> = (0..fg.len()).filter(|&i| !fg[i]).map(coords).collect();
    (0..nz * ny * nx)
        .map(|i| {
            if !fg[i] {
                return 0;
            }
            let p = coords(i);
            background
                .iter()
                .map(|q| {
                    let d = [0, 1, 2].map(|a| (p[a] - q[a]).abs());
                    if chessboard {
                        d[0].max(d[1]).max(d[2])
                    } else {
                        d[0] + d[1] + d[2]
                    }
                })
                .min()
                .expect("fixture has background")
        })
        .collect()
}

/// The issue's 1×6×6 case: one background voxel in the top-right corner.
/// scipy chessboard gives `max(row, 5 − col)`; the octant-only scan gave
/// taxicab-like values up to 2× too large.
#[test]
fn chessboard_propagates_along_mixed_sign_diagonals() {
    let dims = [1usize, 6, 6];
    let mut fg = vec![true; 36];
    fg[5] = false;
    let got = chamfer_distance_transform(&fg, dims, [1.0, 1.0, 1.0], ChamferMetric::Chessboard);
    for row in 0..6i32 {
        for col in 0..6i32 {
            let expected = row.max(5 - col);
            assert_eq!(
                got[(row * 6 + col) as usize],
                expected,
                "({row},{col}): got {}, scipy {expected}",
                got[(row * 6 + col) as usize]
            );
        }
    }
}

/// Random volume with sparse background: chessboard and taxicab equal the
/// exact L∞ / L1 interior distance, as scipy's `distance_transform_cdt`.
#[test]
fn chessboard_and_taxicab_match_brute_force_on_random_volume() {
    let dims = [8usize, 10, 10];
    let n: usize = dims.iter().product();
    let mut state = 2024u32;
    let fg: Vec<bool> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            !(state >> 8).is_multiple_of(20)
        })
        .collect();
    assert!(fg.iter().any(|&f| !f));
    for (metric, chessboard) in [
        (ChamferMetric::Chessboard, true),
        (ChamferMetric::Taxicab, false),
    ] {
        let got = chamfer_distance_transform(&fg, dims, [1.0, 1.0, 1.0], metric);
        let expected = brute_force_cdt(&fg, dims, chessboard);
        let mismatches = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
        assert_eq!(
            mismatches, 0,
            "{metric:?}: {mismatches} of {n} voxels differ"
        );
    }
}
