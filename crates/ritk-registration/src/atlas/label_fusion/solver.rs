//! Dense linear solve for the small joint-error systems.

/// Solve `A x = b` by Gaussian elimination with partial pivoting.
///
/// `a` is the row-major `n × n` matrix and is overwritten; `b` holds the
/// right-hand side and receives `x`. Returns `false`, with `b` unspecified, if
/// `a` is singular to working precision: a pivot at or below `n · ε` times its
/// largest entry, or one that is not a number.
pub(super) fn solve_in_place(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    debug_assert_eq!(a.len(), n * n);
    let largest = a.iter().fold(0.0f64, |max, value| max.max(value.abs()));
    let singular_at = n as f64 * f64::EPSILON * largest;

    for col in 0..n {
        let mut pivot_row = col;
        for row in (col + 1)..n {
            if a[row * n + col].abs() > a[pivot_row * n + col].abs() {
                pivot_row = row;
            }
        }
        let pivot = a[pivot_row * n + col];
        if !(pivot.abs() > singular_at && pivot.is_finite()) {
            return false;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }
        let (above, below) = a.split_at_mut((col + 1) * n);
        let pivot_values = &above[col * n + col..];
        for (offset, row) in below.chunks_exact_mut(n).enumerate() {
            let factor = row[col] / pivot;
            for (value, above) in row[col..].iter_mut().zip(pivot_values) {
                *value -= factor * above;
            }
            b[col + 1 + offset] -= factor * b[col];
        }
    }

    for i in (0..n).rev() {
        let row = &a[i * n..(i + 1) * n];
        let known: f64 = row[i + 1..]
            .iter()
            .zip(&b[i + 1..])
            .map(|(c, x)| c * x)
            .sum();
        b[i] = (b[i] - known) / row[i];
    }
    true
}
