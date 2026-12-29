use super::super::error::{RegistrationError, Result};
use super::super::spatial::build_homogeneous_matrix;
use super::correspondence::RigidCorrespondence;
use super::limits::RANK_TOLERANCE;
use crate::types::AffineTransform;
use leto::{FixedMatrix, FixedVector};

type Matrix3 = FixedMatrix<f64, 3, 3>;
type Vector3 = FixedVector<f64, 3>;

pub(in crate::classical) fn fit_indices(
    correspondences: &[RigidCorrespondence],
    indices: &[usize],
) -> Result<AffineTransform> {
    if indices.len() < 3 {
        return Err(RegistrationError::InvalidInput(format!(
            "rigid fitting needs at least three retained points, got {}",
            indices.len()
        )));
    }
    let pair = |i: usize| &correspondences[indices[i]];
    // The trimming policy tests each cloud independently. Cross-covariance
    // rank alone cannot replace these two geometric checks.
    ensure_non_collinear(indices.len(), |i| pair(i).source_mm, "fixed")?;
    ensure_non_collinear(indices.len(), |i| pair(i).target_mm, "moving")?;
    let fit = leto_ops_rigid::kabsch_rigid_by(indices.len(), |i| {
        let p = pair(i);
        (p.source_mm, p.target_mm)
    })
    .map_err(|err| RegistrationError::NumericalFailure(err.to_string()))?;
    let rotation = std::array::from_fn(|i| fit.rotation[(i / 3, i % 3)]);
    Ok(build_homogeneous_matrix(&rotation, &fit.translation))
}

fn ensure_non_collinear(n: usize, point: impl Fn(usize) -> [f64; 3], context: &str) -> Result<()> {
    let origin = Vector3::new(point(0));
    let mut sum = Vector3::zeros();
    let mut scale = 0.0_f64;
    for i in 0..n {
        let delta = Vector3::new(point(i)) - origin;
        sum += delta;
        for j in 0..3 {
            scale = scale.max(delta[j].abs());
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return Err(RegistrationError::InvalidInput(format!(
            "{context} rigid correspondences are collinear or numerically rank deficient"
        )));
    }
    let center = sum / n as f64;
    let mut covariance = Matrix3::zeros();
    for i in 0..n {
        let point = (Vector3::new(point(i)) - origin - center) / scale;
        covariance += Matrix3::from_rows([
            [
                point[0] * point[0],
                point[0] * point[1],
                point[0] * point[2],
            ],
            [
                point[1] * point[0],
                point[1] * point[1],
                point[1] * point[2],
            ],
            [
                point[2] * point[0],
                point[2] * point[1],
                point[2] * point[2],
            ],
        ]);
    }
    let trace = covariance[(0, 0)] + covariance[(1, 1)] + covariance[(2, 2)];
    let frobenius_squared = (0..3)
        .flat_map(|row| (0..3).map(move |column| covariance[(row, column)].powi(2)))
        .sum::<f64>();
    // For PSD covariance with eigenvalues λᵢ, this is Σᵢ<ⱼ λᵢλⱼ.
    // It is zero exactly for rank < 2; sqrt(epsilon) rejects numerically
    // unresolved second axes without assigning a dimensional scale.
    let second_elementary = ((trace * trace - frobenius_squared) * 0.5).max(0.0);
    if !trace.is_finite() || trace <= 0.0 || second_elementary <= RANK_TOLERANCE * trace * trace {
        return Err(RegistrationError::InvalidInput(format!(
            "{context} rigid correspondences are collinear or numerically rank deficient"
        )));
    }
    Ok(())
}

pub(super) fn squared_residual(transform: &AffineTransform, pair: &RigidCorrespondence) -> f64 {
    let matrix = transform.as_array();
    let mapped = [
        matrix[0] * pair.source_mm[0]
            + matrix[1] * pair.source_mm[1]
            + matrix[2] * pair.source_mm[2]
            + matrix[3],
        matrix[4] * pair.source_mm[0]
            + matrix[5] * pair.source_mm[1]
            + matrix[6] * pair.source_mm[2]
            + matrix[7],
        matrix[8] * pair.source_mm[0]
            + matrix[9] * pair.source_mm[1]
            + matrix[10] * pair.source_mm[2]
            + matrix[11],
    ];
    mapped
        .iter()
        .zip(pair.target_mm.iter())
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum()
}
