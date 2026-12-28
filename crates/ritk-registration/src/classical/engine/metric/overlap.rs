//! A prepared fixed-to-moving metric. One histogram, no volume-sized scratch.

use leto::Array3;
use ritk_statistics::information::parzen::ParzenJointHistogram;

use super::{IntensityRange, MutualInformationMetric, NmiNormalization, ResolvedAxisRange};
use crate::classical::error::{RegistrationError, Result};
use crate::classical::spatial::{transform_point, Grid};
use crate::types::AffineTransform;

/// Evaluation on the finite, supported sample pairs of one pose.
#[derive(Debug, Clone, Copy)]
pub struct OverlapScore {
    /// Pairs contributing to both marginals and the joint histogram.
    pub valid_samples: usize,
    /// Mutual information in nats, before any normalization.
    pub mutual_information: f64,
    /// The configured optimization objective, maximized by the drivers.
    pub value: f64,
}

fn range(grid: Grid<'_>, configured: Option<IntensityRange>) -> Result<ResolvedAxisRange> {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for (i, &v) in grid.data.iter().enumerate() {
        if grid.valid.is_some_and(|valid| !valid[i]) {
            continue;
        }
        if !v.is_finite() {
            return Err(RegistrationError::InvalidInput(format!(
                "non-finite voxel {i}"
            )));
        }
        low = low.min(v);
        high = high.max(v);
    }
    if low > high || !(high - low).is_finite() {
        return Err(RegistrationError::InvalidInput(
            "invalid image extent or range".into(),
        ));
    }
    Ok(match configured {
        Some(r) => ResolvedAxisRange::Range(r),
        None if low == high => ResolvedAxisRange::Constant(low),
        None => ResolvedAxisRange::Range(IntensityRange::try_new(low, high)?),
    })
}

struct Pairs<'a> {
    metric: &'a MutualInformationMetric,
    fixed: Grid<'a>,
    moving: Grid<'a>,
}

impl Pairs<'_> {
    fn visit<const GRADIENT: bool>(
        &self,
        transform: &AffineTransform,
        mut accept: impl FnMut(f64, f64, [f64; 3], [f64; 3]),
    ) {
        let [nx, ny, nz] = self.fixed.size;
        for z in 0..nz {
            for y in 0..ny {
                let start = (z * ny + y) * nx;
                for (x, &f) in self.fixed.data[start..start + nx].iter().enumerate() {
                    let p = [x as f64, y as f64, z as f64];
                    let q = transform_point(&p, transform);
                    let sample = if GRADIENT {
                        self.moving.gradient_sample(q)
                    } else {
                        self.moving.sample::<false>(q)
                    };
                    if let Some((m, gradient)) = sample
                        && self.metric.accepts(f, m)
                    {
                        accept(f, m, p, gradient);
                    }
                }
            }
        }
    }
}

pub(crate) struct Objective<'a> {
    pairs: Pairs<'a>,
    fixed: ResolvedAxisRange,
    moving: ResolvedAxisRange,
    histogram: ParzenJointHistogram,
}

impl<'a> Objective<'a> {
    pub(crate) fn new(
        metric: &'a MutualInformationMetric,
        fixed: &'a Array3<f64>,
        moving: &'a Array3<f64>,
        valid: Option<&'a [bool]>,
    ) -> Result<Self> {
        let invalid = || {
            RegistrationError::InvalidInput(
                "empty or non-contiguous image or incorrect source mask length".into(),
            )
        };
        let pairs = Pairs {
            metric,
            fixed: Grid::new(fixed, None).ok_or_else(invalid)?,
            moving: Grid::new(moving, valid).ok_or_else(invalid)?,
        };
        let fixed = range(pairs.fixed, metric.fixed_range)?;
        let moving = range(pairs.moving, metric.moving_range)?;
        let (fw, mw) = metric.estimator.windows();
        let histogram =
            ParzenJointHistogram::new(fixed.axis(fw, metric.bins)?, moving.axis(mw, metric.bins)?)
                .map_err(|e| RegistrationError::InvalidInput(e.to_string()))?;
        Ok(Self {
            pairs,
            fixed,
            moving,
            histogram,
        })
    }

    pub(in crate::classical::engine) fn score(
        &mut self,
        transform: &AffineTransform,
    ) -> Option<OverlapScore> {
        if !transform.0.iter().all(|v| v.is_finite()) || transform.0[12..] != [0.0, 0.0, 0.0, 1.0] {
            return None;
        }
        let histogram = &mut self.histogram;
        histogram.clear();
        self.pairs
            .visit::<false>(transform, |f, m, _, _| histogram.accumulate(f, m));
        let valid_samples = histogram.mass() as usize;
        if valid_samples == 0 {
            return None;
        }
        let mutual_information = histogram.mutual_information();
        let metric = self.pairs.metric;
        let value = if metric.normalization == NmiNormalization::Unnormalized {
            mutual_information
        } else {
            metric.normalize(histogram, histogram.entropies(), self.fixed, self.moving)
        };
        value.is_finite().then_some(OverlapScore {
            valid_samples,
            mutual_information,
            value,
        })
    }

    pub(in crate::classical::engine) fn initial(
        &mut self,
        transform: &AffineTransform,
    ) -> Result<OverlapScore> {
        self.score(transform).ok_or_else(|| {
            RegistrationError::InvalidInput("invalid transform or no supported overlap".into())
        })
    }

    // Consume and return the workspace so the log tables can reuse the same
    // allocations. Always build them at the requested pose, never a rejected trial.
    pub(in crate::classical::engine) fn gradient(
        self,
        transform: &AffineTransform,
    ) -> Result<(Self, OverlapScore, [f64; 12])> {
        let (workspace, evaluation) = self.try_gradient::<false>(transform, 1);
        let (score, result) = evaluation.ok_or_else(|| {
            RegistrationError::InvalidInput("invalid transform or no supported overlap".into())
        })?;
        Ok((workspace, score, result))
    }

    // Even a rejected trial must return the reusable histogram.
    pub(crate) fn try_gradient<const TRANSLATION: bool>(
        mut self,
        transform: &AffineTransform,
        min_samples: usize,
    ) -> (Self, Option<(OverlapScore, [f64; 12])>) {
        let Some(score) = self
            .score(transform)
            .filter(|s| s.valid_samples >= min_samples)
        else {
            return (self, None);
        };
        let h = (self.pairs.metric.normalization != NmiNormalization::Unnormalized)
            .then(|| self.histogram.entropies());
        let density = self.histogram.into_log_density();
        let mut result = [0.0; 12];
        let metric = self.pairs.metric;
        self.pairs
            .visit::<true>(transform, |f, m, [x, y, z], spatial| {
                let derivatives = density.entropy_derivatives(f, m);
                let d = match h {
                    Some(h) => metric.sample_derivative(h, derivatives),
                    None => derivatives.mutual_information(),
                };
                for (row, slope) in result.chunks_exact_mut(4).zip(spatial) {
                    let weight = d * slope;
                    if !TRANSLATION {
                        row[0] += weight * x;
                        row[1] += weight * y;
                        row[2] += weight * z;
                    }
                    row[3] += weight;
                }
            });
        self.histogram = density.into_empty_histogram();
        (self, Some((score, result)))
    }
}

impl MutualInformationMetric {
    /// Evaluate a fixed-xyz to moving-xyz index map. Automatic ranges are
    /// frozen on the original images. Linear support is [-0.5, size-0.5).
    /// Empty overlap and non-finite input are errors.
    pub fn evaluate_transform(
        &self,
        fixed: &Array3<f64>,
        moving: &Array3<f64>,
        transform: &AffineTransform,
    ) -> Result<OverlapScore> {
        Objective::new(self, fixed, moving, None)?.initial(transform)
    }

    /// Score and derivative with respect to the first three rows of the
    /// fixed-to-moving affine, in row-major order. Membership is held fixed.
    /// At integer knots the interpolant uses its right derivative. Changes in
    /// overlap or explicit range membership can cause discontinuities.
    pub fn value_and_transform_derivative(
        &self,
        fixed: &Array3<f64>,
        moving: &Array3<f64>,
        transform: &AffineTransform,
    ) -> Result<(OverlapScore, [f64; 12])> {
        let (_, score, gradient) =
            Objective::new(self, fixed, moving, None)?.gradient(transform)?;
        Ok((score, gradient))
    }
}
