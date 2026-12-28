//! Registration owns the image metric and coordinate change. Daedalus owns iteration.
use super::{controls, ElastixError, ParameterMap, Result};
use crate::classical::engine::metric::{MutualInformationMetric, Objective};
use crate::types::AffineTransform;
use daedalus::{
    wolfe::{minimize, LbfgsTermination, Outcome},
    ObjectiveError,
};
use leto::Array3;

/// Why the solve stopped at one pyramid level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbfgsStop {
    /// A tolerance or the iteration budget ended the solve.
    Solver(LbfgsTermination),
    /// No acceptable step within the search budget. The last accepted pose is retained.
    LineSearchStalled,
}

/// Per-resolution telemetry, including the initial evaluation and rejected trials.
#[derive(Debug, Clone, Copy)]
pub struct LbfgsLevel {
    /// Number of accepted steps.
    pub iterations: usize,
    /// Number of joint evaluations.
    pub evaluations: usize,
    /// Mutual information in nats, positive sign convention.
    pub metric: f64,
    /// Termination status.
    pub stop: LbfgsStop,
}

// The affine variables are displacements at each half-axis, with
// translations at the centre. Zero increment exactly preserves a warm start.
struct Frame {
    initial: AffineTransform,
    center: [f64; 3],
}
impl Frame {
    fn pose(&self, p: &[f64]) -> AffineTransform {
        let mut m = self.initial.0;
        let (linear, t) = p.split_at(p.len() - 3);
        for row in 0..3 {
            m[4 * row + 3] += t[row];
            if !linear.is_empty() {
                for col in 0..3 {
                    let delta = linear[3 * row + col] / self.center[col].max(1.);
                    m[4 * row + col] += delta;
                    m[4 * row + 3] -= delta * self.center[col];
                }
            }
        }
        AffineTransform(m)
    }

    // Transpose Jacobian of pose; negate because Daedalus minimizes.
    fn pullback(&self, d: [f64; 12], g: &mut [f64]) {
        let (linear, t) = g.split_at_mut(g.len() - 3);
        for row in 0..3 {
            let dt = d[4 * row + 3];
            t[row] = -dt;
            if !linear.is_empty() {
                for col in 0..3 {
                    linear[3 * row + col] =
                        (self.center[col] * dt - d[4 * row + col]) / self.center[col].max(1.);
                }
            }
        }
    }
}

pub(super) fn optimize(
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
    metric: &MutualInformationMetric,
    initial: AffineTransform,
    map: &ParameterMap,
    level: usize,
) -> Result<(AffineTransform, LbfgsLevel)> {
    let mut workspace = Some(Objective::new(metric, fixed, moving, None)?);
    let [z, y, x] = fixed.shape();
    let frame = Frame {
        initial,
        center: [x, y, z].map(|n| (n - 1) as f64 * 0.5),
    };
    let count = if map.get_text("Transform") == Some("TranslationTransform") {
        3
    } else {
        12
    };
    let (config, search) = controls::controls(map, level);
    let mut evaluations = 0;
    let outcome = minimize(&[0.; 12][..count], &config, &search, |p, g| {
        evaluations += 1;
        let objective = workspace.take().expect("restored after every trial");
        let pose = frame.pose(p);
        let min_samples = fixed.len().div_ceil(4);
        let (next, result) = if count == 3 {
            objective.try_gradient::<true>(&pose, min_samples)
        } else {
            objective.try_gradient::<false>(&pose, min_samples)
        };
        workspace = Some(next);
        // Guard against high MI computed over a tiny surviving image fragment.
        let (score, d) = result.ok_or_else(|| ObjectiveError::Domain {
            reason: "less than 25% valid overlap or invalid pose".into(),
        })?;
        frame.pullback(d, g);
        Ok(-score.value)
    })
    .map_err(|source| ElastixError::Optimizer { level, source })?;
    let (parameters, iterations, cost, stop) = match outcome {
        Outcome::Finished(r) => (
            r.parameters,
            r.iterations,
            r.cost,
            LbfgsStop::Solver(r.termination),
        ),
        Outcome::Stalled {
            parameters,
            iterations,
            cost,
            ..
        } => (parameters, iterations, cost, LbfgsStop::LineSearchStalled),
    };
    Ok((
        frame.pose(&parameters),
        LbfgsLevel {
            iterations,
            evaluations,
            metric: -cost,
            stop,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centered_negative_pullback_matches_all_matrix_columns() {
        let frame = Frame {
            initial: AffineTransform::IDENTITY,
            center: [8., 7.5, 4.5],
        };
        let d = std::array::from_fn(|i| i as f64 - 4.);
        for n in [3, 12] {
            let mut g = vec![0.; n];
            frame.pullback(d, &mut g);
            for i in 0..n {
                let f = |s| {
                    let mut p = vec![0.; n];
                    p[i] = s;
                    -frame
                        .pose(&p)
                        .0
                        .iter()
                        .zip(d)
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                };
                let fd = (f(1e-5) - f(-1e-5)) / 2e-5;
                assert!((g[i] - fd).abs() < 1e-8);
            }
        }
    }
}
