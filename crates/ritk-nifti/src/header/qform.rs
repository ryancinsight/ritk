//! The NIfTI qform quaternion of a rigid voxel-to-RAS transform.
//!
//! Port of `nifti_mat44_to_quatern` from `nifti1_io.c` (NIfTI-1.1 reference
//! library), the routine ITK's `NiftiImageIO` and NiBabel's
//! `Nifti1Header.set_qform` use to fill `quatern_b..d` and `pixdim[0]`.

/// Largest deviation of the normalized columns' Gram matrix from identity for
/// which the qform still describes the grid.
///
/// A qform is a rotation and a `qfac` reflection only. `nifti1_io.c`
/// silently replaces a sheared matrix by its nearest orthogonal one; here a
/// sheared grid gets no qform, so the qform never describes a geometry the
/// sform does not. The bound sits two decades above `f32` rounding of a
/// rotated NIfTI-1 sform and far below any real shear (a 0.1° gantry tilt).
const ORTHOGONALITY_TOLERANCE: f64 = 1.0e-5;

/// The qform fields of a rigid grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QformFields {
    /// `quatern_b`, `quatern_c`, `quatern_d`, with `quatern_a >= 0`.
    pub(crate) quaternion: [f64; 3],
    /// `pixdim[0]`: `1` for a proper rotation, `-1` when the third axis is
    /// reflected.
    pub(crate) qfac: f64,
}

/// The qform quaternion of the linear part of `rows`, or `None` when its
/// columns are zero, non-finite or not orthogonal within
/// [`ORTHOGONALITY_TOLERANCE`].
pub(crate) fn qform_from_sform(rows: [[f64; 4]; 3]) -> Option<QformFields> {
    let mut r = [[0.0_f64; 3]; 3];
    for column in 0..3 {
        let norm = (0..3)
            .map(|row| rows[row][column] * rows[row][column])
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return None;
        }
        for row in 0..3 {
            r[row][column] = rows[row][column] / norm;
        }
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let dot = (0..3).map(|row| r[row][i] * r[row][j]).sum::<f64>();
        if dot.abs() > ORTHOGONALITY_TOLERANCE {
            return None;
        }
    }

    let determinant = r[0][0] * (r[1][1] * r[2][2] - r[2][1] * r[1][2])
        - r[1][0] * (r[0][1] * r[2][2] - r[2][1] * r[0][2])
        + r[2][0] * (r[0][1] * r[1][2] - r[1][1] * r[0][2]);
    let qfac = if determinant > 0.0 {
        1.0
    } else {
        for row in &mut r {
            row[2] = -row[2];
        }
        -1.0
    };

    let [[r11, r12, r13], [r21, r22, r23], [r31, r32, r33]] = r;
    let trace = r11 + r22 + r33 + 1.0;
    let (mut a, mut b, mut c, mut d);
    if trace > 0.5 {
        a = 0.5 * trace.sqrt();
        b = 0.25 * (r32 - r23) / a;
        c = 0.25 * (r13 - r31) / a;
        d = 0.25 * (r21 - r12) / a;
    } else {
        let xd = 1.0 + r11 - (r22 + r33);
        let yd = 1.0 + r22 - (r11 + r33);
        let zd = 1.0 + r33 - (r11 + r22);
        if xd > 1.0 {
            b = 0.5 * xd.sqrt();
            c = 0.25 * (r12 + r21) / b;
            d = 0.25 * (r13 + r31) / b;
            a = 0.25 * (r32 - r23) / b;
        } else if yd > 1.0 {
            c = 0.5 * yd.sqrt();
            b = 0.25 * (r12 + r21) / c;
            d = 0.25 * (r23 + r32) / c;
            a = 0.25 * (r13 - r31) / c;
        } else {
            d = 0.5 * zd.sqrt();
            b = 0.25 * (r13 + r31) / d;
            c = 0.25 * (r23 + r32) / d;
            a = 0.25 * (r21 - r12) / d;
        }
        if a < 0.0 {
            (a, b, c, d) = (-a, -b, -c, -d);
        }
    }
    // Readers recover `a` as sqrt(1 - b² - c² - d²); a unit quaternion keeps
    // that argument non-negative after rounding.
    let norm = (a * a + b * b + c * c + d * d).sqrt();
    Some(QformFields {
        quaternion: [b / norm, c / norm, d / norm],
        qfac,
    })
}

#[cfg(test)]
mod tests {
    use super::qform_from_sform;

    #[test]
    fn identity_has_zero_vector_part() {
        let fields = qform_from_sform([
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 3.0, 0.0, 2.0],
            [0.0, 0.0, 4.0, 3.0],
        ])
        .expect("diagonal grid is rigid");
        assert_eq!(fields.quaternion, [0.0, 0.0, 0.0]);
        assert_eq!(fields.qfac, 1.0);
    }

    #[test]
    fn reflected_third_axis_sets_negative_qfac() {
        let fields = qform_from_sform([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        .expect("reflection is rigid");
        assert_eq!(fields.qfac, -1.0);
        // diag(-1, 1, -1) after flipping the third column: 180° about y.
        assert!((fields.quaternion[1].abs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sheared_grid_has_no_qform() {
        assert!(qform_from_sform([
            [1.0, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        .is_none());
    }
}
