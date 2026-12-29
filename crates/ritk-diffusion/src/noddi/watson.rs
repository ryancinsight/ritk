//! Signals of neurites whose directions follow a Watson distribution.

use std::sync::OnceLock;

use super::dot3;

/// Polar and azimuthal nodes of the rule. They bound the error of a signal by 1e-5
/// for every concentration at `b·d_∥` up to 13.6, which is b = 8000 s/mm².
const POLAR: usize = 24;
const AZIMUTHAL: usize = 12;

/// Beyond this many e-folds the density no longer counts.
const TAIL: f64 = 40.0;

/// Neurites around `axis` with the density `exp(κ (μ·v)²)`.
///
/// Averages are integrals over the sphere in coordinates around the axis:
/// Gauss–Legendre along it, and equal steps around it, which converge
/// exponentially for a smooth periodic function. A fixed set of directions misses
/// tight bundles between its points: 300 of them were off by 1 % of the signal at a
/// dispersion index of 0.02, and by 6 % at 0.005.
pub(super) struct Watson {
    axis: [f64; 3],
    /// Cosine and sine of the angle to the axis, and the weight.
    rings: [[f64; 3]; POLAR],
    /// `E[(μ·v)²]`.
    second_moment: f64,
}

impl Watson {
    /// `axis` is a unit vector and `kappa` is not negative.
    pub(super) fn new(axis: [f64; 3], kappa: f64) -> Self {
        let (nodes, _) = rule();
        // The density is even, so one hemisphere is enough. Skip its flat tail.
        let lowest = (1.0 - TAIL / kappa.max(TAIL)).sqrt();
        let mut rings = nodes.map(|[node, weight]| {
            let cosine = lowest + 0.5 * (1.0 - lowest) * (node + 1.0);
            let square = cosine * cosine;
            // Measured from the axis, where the density is largest, so that a large
            // concentration cannot overflow.
            let density = (kappa * (square - 1.0)).exp();
            [cosine, (1.0 - square).max(0.0).sqrt(), weight * density]
        });
        let total: f64 = rings.iter().map(|[_, _, weight]| weight).sum();
        rings.iter_mut().for_each(|ring| ring[2] /= total);
        let second_moment = rings.iter().map(|[cosine, _, w]| w * cosine * cosine).sum();
        Self {
            axis,
            rings,
            second_moment,
        }
    }

    /// Restricted diffusion inside the neurites, as sticks:
    /// `E[exp(−b·d_∥·(g·v)²)]`.
    pub(super) fn sticks(&self, b_d_parallel: f64, gradient: [f64; 3]) -> f64 {
        let (_, steps) = rule();
        let along = dot3(gradient, self.axis);
        let across = (1.0 - along * along).max(0.0).sqrt();
        let ring = |[cosine, sine, weight]: &[f64; 3]| {
            let (centre, radius) = (along * cosine, across * sine);
            let signal = |step: &f64| (-b_d_parallel * (centre + radius * step).powi(2)).exp();
            weight * steps.iter().map(signal).sum::<f64>()
        };
        self.rings.iter().map(ring).sum::<f64>() / AZIMUTHAL as f64
    }

    /// `E[(g·v)²]`, the share of the parallel diffusivity seen along `gradient` that
    /// dispersion leaves.
    pub(super) fn alignment(&self, gradient: [f64; 3]) -> f64 {
        let along = dot3(gradient, self.axis).powi(2);
        self.second_moment * along + 0.5 * (1.0 - self.second_moment) * (1.0 - along)
    }

    /// Hindered diffusion around the neurites (Zhang et al. 2012, eq. 4):
    /// `exp(−b·gᵀDg)` with `D = E[d_⊥ I + (d_∥ − d_⊥) vvᵀ]` and the tortuosity
    /// `d_⊥ = d_∥·(1 − f_intra)`.
    pub(super) fn hindered(&self, b_d_parallel: f64, gradient: [f64; 3], f_intra: f64) -> f64 {
        let f_intra = f_intra.clamp(0.0, 1.0);
        let share = 1.0 - f_intra * (1.0 - self.alignment(gradient));
        (-b_d_parallel * share).exp()
    }
}

/// Tissue signal without free water, as a share of `S₀`, and its slopes.
pub(super) struct TissueSignal {
    pub(super) value: f64,
    pub(super) by_f_intra: f64,
    /// By the concentration `κ`.
    pub(super) by_kappa: f64,
    /// By the cosine of the angle between the gradient and the axis.
    pub(super) by_along: f64,
}

impl Watson {
    /// `f_intra·sticks + (1 − f_intra)·hindered` with its slopes.
    ///
    /// The density is `exp(κx²)` in the cosine `x` to the axis, so the slope of an
    /// average `E[s]` by `κ` is the covariance `E[s·x²] − E[s]·E[x²]`.
    pub(super) fn tissue(
        &self,
        b_d_parallel: f64,
        gradient: [f64; 3],
        f_intra: f64,
    ) -> TissueSignal {
        let (_, steps) = rule();
        let along = dot3(gradient, self.axis);
        // Off zero, where the terms that this divides cancel.
        let across = (1.0 - along * along).max(1e-18).sqrt();
        let (mut sticks, mut sticks_by_square, mut sticks_by_along) = (0.0, 0.0, 0.0);
        let mut fourth_moment = 0.0;
        for [cosine, sine, weight] in self.rings {
            let (mut ring, mut ring_by_along) = (0.0, 0.0);
            for step in steps {
                let projection = along * cosine + across * sine * step;
                let signal = (-b_d_parallel * projection * projection).exp();
                ring += signal;
                ring_by_along += signal * projection * (cosine - along / across * sine * step);
            }
            let square = cosine * cosine;
            sticks += weight * ring;
            sticks_by_square += weight * ring * square;
            sticks_by_along += weight * ring_by_along;
            fourth_moment += weight * square * square;
        }
        let share = 1.0 / AZIMUTHAL as f64;
        sticks *= share;
        let sticks_by_kappa = share * sticks_by_square - sticks * self.second_moment;
        sticks_by_along *= -2.0 * b_d_parallel * share;

        let alignment = self.alignment(gradient);
        let moment_by_kappa = fourth_moment - self.second_moment * self.second_moment;
        let alignment_by_kappa = moment_by_kappa * (1.5 * along * along - 0.5);
        let alignment_by_along = along * (3.0 * self.second_moment - 1.0);
        let hindered = self.hindered(b_d_parallel, gradient, f_intra);
        let hindered_by_alignment = -b_d_parallel * f_intra * hindered;

        let extra = 1.0 - f_intra;
        TissueSignal {
            value: f_intra * sticks + extra * hindered,
            by_f_intra: sticks - hindered + extra * b_d_parallel * (1.0 - alignment) * hindered,
            by_kappa: f_intra * sticks_by_kappa
                + extra * hindered_by_alignment * alignment_by_kappa,
            by_along: f_intra * sticks_by_along
                + extra * hindered_by_alignment * alignment_by_along,
        }
    }
}

/// Gauss–Legendre nodes and weights on `[−1, 1]`, and the cosines of equal steps
/// over half a turn, which the reflection across the plane of axis and gradient
/// completes.
fn rule() -> &'static ([[f64; 2]; POLAR], [f64; AZIMUTHAL]) {
    static RULE: OnceLock<([[f64; 2]; POLAR], [f64; AZIMUTHAL])> = OnceLock::new();
    RULE.get_or_init(|| {
        let (nodes, weights) = leto_ops::gauss_legendre_nodes_weights(POLAR)
            .expect("invariant: Newton's iteration converges for 24 nodes");
        let step = std::f64::consts::PI / AZIMUTHAL as f64;
        (
            std::array::from_fn(|i| [nodes[i], weights[i]]),
            std::array::from_fn(|i| ((i as f64 + 0.5) * step).cos()),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::Watson;

    /// `(κ, b·d_∥, g·μ)`, then the stick signal and `E[(μ·v)²]` by a 400 × 256 point
    /// product rule in SciPy. The moments agree with Dawson's integral to 1e-13.
    #[test]
    fn averages_match_a_dense_reference() {
        for ([kappa, b_d, along], [sticks, moment]) in [
            ([63.7, 3.4, 1.0], [0.0352712905912, 0.984173049916]),
            ([63.7, 3.4, 0.3], [0.732527244894, 0.984173049916]),
            ([21.2, 5.1, 0.8], [0.0568514243279, 0.95155629941]),
            ([6.3, 1.19, 0.5], [0.746291356831, 0.818203060342]),
            ([1.0, 3.4, 0.0], [0.528593533733, 0.429230705828]),
        ] {
            // An axis off the coordinate axes, and a gradient at the given angle.
            let axis = [0.48, 0.64, 0.6];
            let side = [0.8, -0.6, 0.0];
            let across = (1.0_f64 - along * along).sqrt();
            let gradient = [0, 1, 2].map(|i| along * axis[i] + across * side[i]);
            let watson = Watson::new(axis, kappa);
            let got = watson.sticks(b_d, gradient);
            assert!((got - sticks).abs() < 5e-6, "κ {kappa}: {got} for {sticks}");
            let got = watson.alignment(axis);
            assert!((got - moment).abs() < 1e-9, "κ {kappa}: {got} for {moment}");
        }
    }

    #[test]
    fn extreme_concentrations_stay_finite() {
        let axis = [0.0, 0.0, 1.0];
        let uniform = Watson::new(axis, 0.0);
        assert!((uniform.alignment(axis) - 1.0 / 3.0).abs() < 1e-12);
        let bundle = Watson::new(axis, 1e6);
        assert!((bundle.sticks(3.4, axis) - (-3.4_f64).exp()).abs() < 1e-6);
        assert!((bundle.sticks(3.4, [1.0, 0.0, 0.0]) - 1.0).abs() < 1e-5);
    }
}
