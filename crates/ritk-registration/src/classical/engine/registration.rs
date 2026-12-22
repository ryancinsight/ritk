use super::super::error::{RegistrationError, Result};
use super::super::spatial::{
    apply_affine_perturbation, apply_transform_perturbation, build_homogeneous_matrix,
    center_points, compute_centroid, compute_fre, extract_spatial_transform,
    generate_affine_perturbations, generate_transform_perturbations, kabsch_algorithm,
    SpatialTransform,
};
use super::config::ClassicalConfig;
use super::metric::{MutualInformationMetric, Objective};
use super::result::RegistrationResult;
use crate::types::AffineTransform;
use crate::validation::{ConvergenceStatus, RegistrationQualityMetrics};
use leto::{Array1, Array2, Array3, FixedMatrix};

use super::super::temporal::{TemporalSync, TemporalSyncError, TemporalSyncResult};

type Matrix3 = FixedMatrix<f64, 3, 3>;

#[derive(Clone, Copy)]
enum Motion {
    Translation,
    Rigid,
    Affine,
}

/// Orchestrator for classical (non-ML) image registration algorithms.
///
/// Provides landmark-based and intensity-based registration using:
/// - Kabsch SVD for rigid landmark alignment
/// - Mutual information hill-climbing for intensity-based rigid/affine registration
///
/// For intensity registration, `reference` is fixed and `volume` is moving.
/// Both the starting pose and the result map fixed xyz indices into moving
/// xyz indices. Each trial must retain at least a quarter of the initial
/// supported pair count. A starting pose with no overlap is an error.
#[derive(Debug, Clone)]
pub struct ImageRegistration {
    config: ClassicalConfig,
    similarity: MutualInformationMetric,
}

impl ImageRegistration {
    /// Create a new ImageRegistration engine with default configuration.
    pub fn new() -> Self {
        Self {
            config: ClassicalConfig::default(),
            similarity: MutualInformationMetric::default(),
        }
    }

    /// Create with explicit configuration.
    pub fn with_config(config: ClassicalConfig, similarity: MutualInformationMetric) -> Self {
        Self { config, similarity }
    }

    /// Landmark-based rigid registration using Kabsch SVD.
    ///
    /// Computes optimal rotation R and translation t minimizing:
    ///   min sum ||p_fixed_i - (R * p_moving_i + t)||^2
    pub fn rigid_registration_landmarks(
        &self,
        fixed: &Array2<f64>,
        moving: &Array2<f64>,
    ) -> Result<RegistrationResult> {
        if fixed.shape()[0] != moving.shape()[0] {
            return Err(RegistrationError::InvalidInput(
                "Point sets must have same number of points".to_string(),
            ));
        }
        if fixed.shape()[1] != 3 || moving.shape()[1] != 3 {
            return Err(RegistrationError::InvalidInput(
                "Points must be 3D (3 columns)".to_string(),
            ));
        }

        // Compute centroids and center the point sets
        let centroid_fixed = compute_centroid(fixed);
        let centroid_moving = compute_centroid(moving);
        let fixed_centered = center_points(fixed, &centroid_fixed);
        let moving_centered = center_points(moving, &centroid_moving);

        // Kabsch SVD for optimal rotation
        let rotation = kabsch_algorithm(&fixed_centered, &moving_centered)?;

        // Translation: t = centroid_fixed - R * centroid_moving
        let r = Matrix3::from_rows([
            [rotation[0], rotation[1], rotation[2]],
            [rotation[3], rotation[4], rotation[5]],
            [rotation[6], rotation[7], rotation[8]],
        ]);
        let t = centroid_fixed - r * centroid_moving;
        let translation = [t[0], t[1], t[2]];

        // Build homogeneous transformation matrix
        let transform = build_homogeneous_matrix(&rotation, &translation);

        // Compute Fiducial Registration Error (FRE)
        let fre = compute_fre(fixed, moving, &rotation, &translation);

        Ok(RegistrationResult {
            transform,
            spatial: SpatialTransform::RigidBody {
                rotation,
                translation,
            },
            quality: RegistrationQualityMetrics {
                fre: Some(fre),
                tre: None,
                mutual_information: 0.0,
                correlation_coefficient: 0.0,
                normalized_cross_correlation: 0.0,
                convergence: ConvergenceStatus::Converged,
                iterations: 1,
                final_cost: fre,
            },
        })
    }

    /// Maximize overlap MI using six rigid degrees of freedom.
    pub fn rigid_registration_mutual_info(
        &self,
        volume: &Array3<f64>,
        reference: &Array3<f64>,
        initial_transform: &AffineTransform,
    ) -> Result<RegistrationResult> {
        self.optimize(volume, reference, initial_transform, Motion::Rigid, None)
    }

    /// Maximize overlap MI with axis steps and analytic translation refinement.
    /// The returned transform maps fixed indices to moving indices.
    pub fn translation_registration_mutual_info(
        &self,
        volume: &Array3<f64>,
        reference: &Array3<f64>,
        initial_transform: &AffineTransform,
    ) -> Result<RegistrationResult> {
        self.optimize(
            volume,
            reference,
            initial_transform,
            Motion::Translation,
            None,
        )
    }

    /// Maximize overlap MI with rotation, translation, scale and shear steps.
    pub fn affine_registration_mutual_info(
        &self,
        volume: &Array3<f64>,
        reference: &Array3<f64>,
        initial_transform: &AffineTransform,
    ) -> Result<RegistrationResult> {
        self.optimize(volume, reference, initial_transform, Motion::Affine, None)
    }

    /// As [`Self::affine_registration_mutual_info`], with moving-grid validity.
    /// Every corner with nonzero interpolation weight must be supported.
    pub fn affine_registration_mutual_info_masked(
        &self,
        volume: &Array3<f64>,
        reference: &Array3<f64>,
        initial_transform: &AffineTransform,
        valid: &[bool],
    ) -> Result<RegistrationResult> {
        self.optimize(
            volume,
            reference,
            initial_transform,
            Motion::Affine,
            Some(valid),
        )
    }

    fn optimize(
        &self,
        moving: &Array3<f64>,
        fixed: &Array3<f64>,
        initial: &AffineTransform,
        motion: Motion,
        valid: Option<&[bool]>,
    ) -> Result<RegistrationResult> {
        let step = self.config.step_multiplier;
        if step <= 0.0 || !step.is_finite() {
            let name = match motion {
                Motion::Translation => "translation",
                Motion::Rigid => "rigid",
                Motion::Affine => "affine",
            };
            return Err(RegistrationError::InvalidInput(format!(
                "{name} step_multiplier must be finite and positive, got {step}"
            )));
        }
        let mut objective = Objective::new(&self.similarity, fixed, moving, valid)?;
        let mut current = *initial;
        let mut score = objective.initial(initial)?;
        // Keep the initial overlap as the reference. Re-basing on each
        // winner would allow a sequence of steps to shrink to a tiny patch.
        let minimum = score.valid_samples.div_ceil(4);
        let mut iteration = 0;
        let identical = valid.is_none()
            && *initial == AffineTransform::IDENTITY
            && fixed.shape() == moving.shape()
            && fixed.as_slice() == moving.as_slice();

        while !identical && iteration < self.config.max_iterations {
            let mut best = (current, score);
            let mut consider = |trial: AffineTransform| {
                if let Some(candidate) = objective.score(&trial)
                    && candidate.valid_samples >= minimum
                    && candidate.value > best.1.value
                {
                    best = (trial, candidate);
                }
            };
            match motion {
                Motion::Translation => {
                    for axis in 0..3 {
                        for direction in [-1.0, 1.0] {
                            let mut trial = current;
                            trial.0[axis * 4 + 3] += direction * step;
                            consider(trial);
                        }
                    }
                }
                Motion::Rigid => {
                    for delta in generate_transform_perturbations() {
                        consider(apply_transform_perturbation(
                            &current,
                            &delta.map(|v| v * step),
                        ));
                    }
                }
                Motion::Affine => {
                    for delta in generate_affine_perturbations() {
                        consider(apply_affine_perturbation(
                            &current,
                            &delta.map(|v| v * step),
                        ));
                    }
                }
            }

            // At an axis plateau, use the translation columns of the full
            // Jacobian. Re-evaluate support and actual improvement at each
            // trial: the analytic slope cannot predict a membership change.
            if matches!(motion, Motion::Translation)
                && best.1.value == score.value
                && self.similarity.is_smooth()
            {
                let (workspace, _, g) = objective.gradient(&current)?;
                objective = workspace;
                let norm = g[3].hypot(g[7]).hypot(g[11]);
                if norm.is_finite() && norm > 0.0 {
                    let mut length = step;
                    for _ in 0..12 {
                        let mut trial = current;
                        for j in [3, 7, 11] {
                            trial.0[j] += length * (g[j] / norm);
                        }
                        if let Some(candidate) = objective.score(&trial)
                            && candidate.valid_samples >= minimum
                            && candidate.value > score.value
                        {
                            best = (trial, candidate);
                            break;
                        }
                        length *= 0.5;
                    }
                }
            }
            let improvement = best.1.value - score.value;
            if improvement <= 0.0 {
                break;
            }
            (current, score) = best;
            iteration += 1;
            if improvement < self.config.tolerance {
                break;
            }
        }
        Ok(RegistrationResult {
            transform: current,
            spatial: extract_spatial_transform(&current)?,
            quality: RegistrationQualityMetrics {
                fre: None,
                tre: None,
                mutual_information: score.value,
                correlation_coefficient: 0.0,
                normalized_cross_correlation: 0.0,
                convergence: if iteration < self.config.max_iterations {
                    ConvergenceStatus::Converged
                } else {
                    ConvergenceStatus::MaxIterationsReached
                },
                iterations: iteration,
                final_cost: -score.value,
            },
        })
    }

    /// Synchronize temporal signals from multi-modal acquisitions.
    ///
    /// Uses cross-correlation phase estimation to find optimal temporal shift.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalSyncError`] when the inputs have mismatched or
    /// insufficient lengths, contain non-finite samples, are unidentifiable,
    /// or no searched overlap has a defined correlation.
    pub fn temporal_synchronization(
        &self,
        signal1: &Array1<f64>,
        signal2: &Array1<f64>,
    ) -> core::result::Result<TemporalSyncResult, TemporalSyncError> {
        let sync = TemporalSync::new();
        sync.synchronize(signal1, signal2)
    }
}

impl Default for ImageRegistration {
    fn default() -> Self {
        Self::new()
    }
}
