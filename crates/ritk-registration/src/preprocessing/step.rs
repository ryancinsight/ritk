//! `IntensityRescaleMode` and `PreprocessingStep` — step type definitions.

/// Intensity normalization (rescaling) mode for the preprocessing pipeline.
#[derive(Debug, Clone)]
pub enum IntensityRescaleMode {
    /// z-score: (x - mu) / sigma.  Constant images produce all-zero output.
    ZScore,
    /// Min-max rescale to [out_min, out_max].
    MinMax { out_min: f32, out_max: f32 },
}

/// A single preprocessing step.
#[derive(Debug, Clone)]
pub enum PreprocessingStep {
    N4BiasCorrection {
        n_iterations: u32,
        n_fitting_levels: u32,
    },
    IntensityNormalization {
        mode: IntensityRescaleMode,
    },
    Clamp {
        lower: f32,
        upper: f32,
    },
    /// Zero out voxels where `mask[i] == 0`.  `mask.len()` must equal voxel count.
    Masking {
        mask: Vec<u8>,
        dims: [usize; 3],
    },
    /// Gaussian smoothing with an isotropic physical sigma (mm). `0` leaves
    /// the image unchanged; a negative, `NaN` or infinite sigma is an error.
    Smoothing {
        sigma: f32,
    },
}

/// The validated sigma of a [`PreprocessingStep::Smoothing`] step, shared by
/// both executors: `None` for `0`, an error for a negative, `NaN` or infinite
/// sigma instead of a silently skipped smoothing step (#1618).
pub(super) fn smoothing_sigma(sigma: f32) -> anyhow::Result<Option<ritk_filter::GaussianSigma>> {
    ritk_filter::GaussianSigma::try_optional(f64::from(sigma))
        .map_err(|error| anyhow::anyhow!("preprocessing {error}"))
}
