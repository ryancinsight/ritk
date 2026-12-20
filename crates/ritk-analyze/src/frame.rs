//! The world frame of an Analyze pair: SPM's default, in RITK's LPS (#1675).
//!
//! SPM, nibabel (`Spm99AnalyzeHeader`, `default_x_flip`), FSL and ITK's
//! SPM-flavour Analyze IO read a header-only pair in the RAS affine
//! `diag(-sx, sy, sz)` with 1-based voxel `originator` at world zero, and keep
//! a full RAS affine in the SPM `.mat` sidecar. RITK's world is LPS, which is
//! `diag(-1, -1, 1) · RAS`, the conversion ritk-nifti applies to a NIfTI
//! sform. In RITK, file X therefore advances `+x`, file Y `-y` and file Z
//! `+z`, and voxel 0 sits at
//! `(-(o1 - 1)·sx, +(o2 - 1)·sy, -(o3 - 1)·sz)`.

use ritk_image::FileAxesAffine;
use ritk_spatial::Direction;

/// LPS sign of the world axis each file axis `[X, Y, Z]` advances.
pub(crate) const FILE_AXIS_SIGN: [f64; 3] = [1.0, -1.0, 1.0];

/// The direction of a header-only Analyze pair over RITK's tensor axes
/// `[z, y, x]`: tensor axis 0 (file Z) along `+z`, axis 1 (file Y) along
/// `-y` and axis 2 (file X) along `+x`.
///
/// It is the direction SPM, nibabel, FSL and ITK give an Analyze image
/// without a sidecar, expressed in LPS. The writers relabel every image onto
/// the signed axis permutation nearest to it.
#[must_use]
pub const fn analyze_direction() -> Direction<3> {
    Direction::from_rows([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
}

/// `-value`, except that both zeros give `+0.0`, as nibabel's `np.dot` with
/// a sign matrix does. Every nonzero value is negated exactly.
pub(crate) fn negate(value: f64) -> f64 {
    0.0 - value
}

/// `diag(-1, -1, 1) · affine`, between LPS and RAS in either direction. The
/// result holds no `-0.0`: the third row's `-0.0` entries become `+0.0` too.
pub(crate) fn swap_lps_ras(affine: &FileAxesAffine) -> FileAxesAffine {
    [
        affine[0].map(negate),
        affine[1].map(negate),
        affine[2].map(|value| value + 0.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::{swap_lps_ras, FILE_AXIS_SIGN};
    use crate::analyze_direction;

    /// Both zeros come out `+0.0` on every row, and every other value is
    /// negated exactly on the first two rows and kept on the third.
    #[test]
    fn swapping_lps_and_ras_keeps_no_negative_zero() {
        let affine = [
            [0.0, -0.0, 1.5, -0.4],
            [-0.0, 0.0, -2.0, 10.3],
            [-0.0, 0.0, 3.0, -5.25],
        ];
        let swapped = swap_lps_ras(&affine);
        let expected = [
            [0.0, 0.0, -1.5, 0.4],
            [0.0, 0.0, 2.0, -10.3],
            [0.0, 0.0, 3.0, -5.25],
        ];
        assert_eq!(
            swapped.map(|row| row.map(f64::to_bits)),
            expected.map(|row| row.map(f64::to_bits))
        );
        assert_eq!(
            swap_lps_ras(&swapped),
            affine,
            "an involution up to zero signs"
        );
    }

    /// Tensor axis `2 - a` of the header direction is file axis `a`, along
    /// the world axis `a` with sign `FILE_AXIS_SIGN[a]`.
    #[test]
    fn the_header_direction_is_the_file_axis_signs() {
        let direction = analyze_direction();
        for (file_axis, sign) in FILE_AXIS_SIGN.into_iter().enumerate() {
            for row in 0..3 {
                let expected = if row == file_axis { sign } else { 0.0 };
                assert_eq!(direction[(row, 2 - file_axis)], expected);
            }
        }
    }
}
