//! Landmark adapter. Leto fits source to target. RITK takes fixed first.
use super::error::SpatialError;
use leto::{Array2, FixedMatrix, FixedVector};

type Matrix3 = FixedMatrix<f64, 3, 3>;
type Vector3 = FixedVector<f64, 3>;

pub(crate) fn landmark_fit(
    fixed: &Array2<f64>,
    moving: &Array2<f64>,
) -> Result<([f64; 9], [f64; 3]), SpatialError> {
    if fixed.shape() != moving.shape() || fixed.shape()[1] != 3 {
        return Err(SpatialError::InvalidPointSet(
            "expected matching N by 3 arrays".into(),
        ));
    }
    let fit = if let (Some(src), Some(dst)) = (moving.as_slice(), fixed.as_slice()) {
        leto_ops_rigid::kabsch_rigid_arrays(src.as_chunks::<3>().0, dst.as_chunks::<3>().0)
    } else {
        leto_ops_rigid::kabsch_rigid_by(fixed.shape()[0], |i| {
            (
                std::array::from_fn(|j| moving[[i, j]]),
                std::array::from_fn(|j| fixed[[i, j]]),
            )
        })
    }
    .map_err(|err| match err {
        leto_ops_rigid::AlignmentError::Svd(_) => SpatialError::SvdConvergence(err.to_string()),
        _ => SpatialError::InvalidPointSet(err.to_string()),
    })?;
    let rotation = std::array::from_fn(|i| fit.rotation[(i / 3, i % 3)]);
    Ok((rotation, fit.translation))
}

/// Compute Fiducial Registration Error (FRE).
///
/// FRE = sqrt(mean‖R·p_moving + t − p_fixed‖²) over N landmarks.
pub(crate) fn compute_fre(
    fixed: &Array2<f64>,
    moving: &Array2<f64>,
    rotation: &[f64; 9],
    translation: &[f64; 3],
) -> f64 {
    let r = Matrix3::from_rows([
        [rotation[0], rotation[1], rotation[2]],
        [rotation[3], rotation[4], rotation[5]],
        [rotation[6], rotation[7], rotation[8]],
    ]);
    let t = Vector3::new([translation[0], translation[1], translation[2]]);

    let residual = |pf: [f64; 3], pm: [f64; 3]| {
        let err = Vector3::new(pf) - (r * Vector3::new(pm) + t);
        err.dot(&err)
    };
    let n = fixed.shape()[0];
    let sum_sq: f64 = if let (Some(src), Some(dst)) = (moving.as_slice(), fixed.as_slice()) {
        dst.as_chunks::<3>()
            .0
            .iter()
            .zip(src.as_chunks::<3>().0)
            .map(|(&a, &b)| residual(a, b))
            .sum()
    } else {
        (0..n)
            .map(|i| {
                residual(
                    std::array::from_fn(|j| fixed[[i, j]]),
                    std::array::from_fn(|j| moving[[i, j]]),
                )
            })
            .sum()
    };
    (sum_sq / n as f64).sqrt()
}
