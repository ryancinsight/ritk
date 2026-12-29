use super::super::error::{RegistrationError, Result};
use super::limits::ROTATION_LOG_BRANCH_TOLERANCE;
use crate::types::AffineTransform;
use leto_rigid::{
    geometry::{se3_exp, se3_log_columns},
    Vector3,
};

#[inline]
fn checked_log(transform: &AffineTransform) -> Result<[f64; 6]> {
    let m = transform.as_array();
    if m[12..].iter().any(|v| !v.is_finite()) {
        return Err(RegistrationError::NumericalFailure(
            "non-finite rigid transform".into(),
        ));
    }
    let col = |j: usize| Vector3::new(m[j], m[4 + j], m[8 + j]);
    // Unlike an isolated logarithm, averaging across the cut is ambiguous.
    // Preserve RITK's threshold on |sin(theta)| in the negative cosine half.
    let skew = Vector3::<f64>::new(m[9] - m[6], m[2] - m[8], m[4] - m[1]);
    if m[0] + m[5] + m[10] < 1.0
        && skew.norm_squared() <= (2.0 * ROTATION_LOG_BRANCH_TOLERANCE).powi(2)
    {
        return Err(RegistrationError::NumericalFailure(
            "principal rigid logarithm is unresolved at the 180-degree rotation branch".into(),
        ));
    }
    se3_log_columns(col(0), col(1), col(2), col(3)).ok_or_else(|| {
        RegistrationError::NumericalFailure("invalid rotation or non-finite rigid logarithm".into())
    })
}

pub(super) fn symmetric_mean(
    forward: &AffineTransform,
    reverse: &AffineTransform,
) -> Result<AffineTransform> {
    let invalid =
        || RegistrationError::NumericalFailure("non-finite rigid logarithm or exponential".into());
    let a = checked_log(forward)?;
    // Away from the excluded half turns log(B⁻¹) = -log(B).
    let b = checked_log(reverse)?;
    let mean = se3_exp(std::array::from_fn(|i| 0.5 * a[i] - 0.5 * b[i])).ok_or_else(invalid)?;
    let r = mean.rotation.into_inner().to_rotation_matrix3();
    Ok(super::super::spatial::build_homogeneous_matrix(
        &std::array::from_fn(|i| r[(i / 3, i % 3)]),
        mean.translation.as_array(),
    ))
}
