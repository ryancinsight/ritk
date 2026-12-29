//! solve_in_place unit tests.

use crate::atlas::label_fusion::solver::solve_in_place;

fn assert_solution(mut a: Vec<f64>, mut b: Vec<f64>, want: &[f64]) {
    assert!(solve_in_place(&mut a, &mut b), "the system is regular");
    for (got, want) in b.iter().zip(want) {
        assert!((got - want).abs() < 1e-12, "{got} != {want}");
    }
}

/// 2×2 identity system: Ix = [3, 7] → x = [3, 7].
#[test]
fn solve_identity_2x2() {
    assert_solution(vec![1.0, 0.0, 0.0, 1.0], vec![3.0, 7.0], &[3.0, 7.0]);
}

/// 2×2 system: [[2, 1], [1, 3]] x = [5, 10] → x = [1, 3].
///
/// Verification: 2·1 + 1·3 = 5 ✓, 1·1 + 3·3 = 10 ✓.
#[test]
fn solve_2x2_known() {
    assert_solution(vec![2.0, 1.0, 1.0, 3.0], vec![5.0, 10.0], &[1.0, 3.0]);
}

/// Two row swaps: 2y + z = 7, x + z = 4, 4x + y = 6 → x = [1, 2, 3].
#[test]
fn solve_3x3_with_row_swaps() {
    assert_solution(
        vec![0.0, 2.0, 1.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0],
        vec![7.0, 4.0, 6.0],
        &[1.0, 2.0, 3.0],
    );
}

/// 1×1 system: [4] x = [8] → x = 2.
#[test]
fn solve_1x1() {
    assert_solution(vec![4.0], vec![8.0], &[2.0]);
}

/// Singularity is judged against the size of the entries, not a fixed number.
#[test]
fn singular_systems_are_refused_at_every_scale() {
    for scale in [1e-20, 1.0, 1e20] {
        let regular = [2.0, 1.0, 1.0, 2.0].map(|v| v * scale);
        assert_solution(regular.to_vec(), vec![3.0 * scale; 2], &[1.0, 1.0]);
        let mut equal_rows = [scale; 4];
        assert!(!solve_in_place(&mut equal_rows, &mut [1.0, 1.0]));
    }
    assert!(!solve_in_place(&mut [0.0; 4], &mut [1.0, 1.0]));
    assert!(!solve_in_place(&mut [f64::NAN; 4], &mut [1.0, 1.0]));
}
