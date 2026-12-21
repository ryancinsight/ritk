//! Mutual information estimators via histogram binning.
//!
//! # Definitions
//!
//! I(X;Y) = H(X) + H(Y) − H(X,Y)   (Shannon 1948)
//!
//! NMI(X,Y) = (H(X) + H(Y)) / H(X,Y)   (Studholme et al. 1999)
//!
//! I_mattes(X;Y) = MI of a box (fixed) × cubic B-spline (moving) Parzen joint
//!                 density   (Mattes et al. 2003)
//!
//! I(X;Y|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z)   (conditional MI)
//!
//! II(X;Y;Z) = I(X;Y) − I(X;Y|Z)   (interaction information, Mcgill 1954)
//!           = I(X;Y) + I(X;Z) − I(X;Y,Z) (equivalent formulation)

use anyhow::{bail, Result};

use eunomia::NumericElement;

use super::entropy::{joint_entropy_n, marginal_entropy};
use super::parzen::{ParzenAxis, ParzenJointHistogram, ParzenWindow};
use tyche_core::statistics::information::hard_pair_entropies;

/// Standard bivariate mutual information I(X;Y) = H(X) + H(Y) − H(X,Y).
///
/// Rounding noise around zero is collapsed to zero; a larger negative is an
/// error because it indicates inconsistent entropy terms.
///
/// # Errors
/// Propagates errors from [`super::entropy::joint_entropy`] and [`marginal_entropy`], and
/// reports an estimate negative beyond the rounding budget.
pub fn mutual_information(a: &[f32], b: &[f32], num_bins: usize) -> Result<f64> {
    if a.len() != b.len() {
        bail!("channel lengths differ: {} vs {}", a.len(), b.len());
    }
    if a.is_empty() {
        bail!("inputs must not be empty");
    }
    let entropies = hard_pair_entropies(a, b, num_bins)?;
    let (h_a, h_b, h_ab) = (entropies.first, entropies.second, entropies.joint);
    non_negative_information(h_a + h_b - h_ab, "mutual information")
}

/// Collapse a mutual-information value's rounding error to zero, rejecting a
/// genuinely negative one.
///
/// MI is non-negative by Jensen's inequality, but it is computed here as a
/// difference of independently summed entropies, so cancellation can push an
/// exact zero a few ulps below it. Clamping that away is right. Clamping away
/// a substantial negative is not: the only things that produce one are
/// estimator defects — binning that differs between the marginal and joint
/// histograms, or a distribution that does not sum to one — and returning
/// `0.0` presents the defect as a valid "these share no information" answer,
/// which a registration metric will happily optimise against.
///
/// Tolerance: each entropy is a sum of at most `num_bins^k` terms `-p·ln p`,
/// bounded in magnitude by `ln(num_bins^k)`. At f64's 2.2e-16 relative
/// precision, worst-case accumulation across the four entropies of the
/// conditional form stays far below 1e-9 for any bin count a histogram
/// estimator can populate.
///
/// # Errors
///
/// Returns an error when `value` is negative beyond that rounding budget.
fn non_negative_information(value: f64, quantity: &str) -> Result<f64> {
    /// Largest negative excursion attributable to floating-point cancellation.
    const ROUNDING_BUDGET: f64 = 1e-9;

    if value < -ROUNDING_BUDGET {
        bail!(
            "{quantity} evaluated to {value}, negative beyond the {ROUNDING_BUDGET} rounding \
             budget; the entropy terms are inconsistent"
        );
    }
    Ok(value.max(0.0))
}

/// Normalized mutual information NMI(X,Y) = (H(X) + H(Y)) / H(X,Y).
///
/// Returns `1.0` when H(X,Y) < ε (both signals are identical constants).
/// NMI ∈ [1.0, 2.0]: value 1 means independent; value 2 means identical.
///
/// # Errors
/// Propagates errors from [`super::entropy::joint_entropy`] and [`marginal_entropy`].
pub fn normalized_mutual_information(a: &[f32], b: &[f32], num_bins: usize) -> Result<f64> {
    if a.len() != b.len() {
        bail!("channel lengths differ: {} vs {}", a.len(), b.len());
    }
    if a.is_empty() {
        bail!("inputs must not be empty");
    }
    let entropies = hard_pair_entropies(a, b, num_bins)?;
    let (h_a, h_b, h_ab) = (entropies.first, entropies.second, entropies.joint);
    if h_ab < f64::EPSILON {
        return Ok(1.0);
    }
    Ok((h_a + h_b) / h_ab)
}

/// Symmetric uncertainty U(X;Y) = 2·I(X;Y) / (H(X)+H(Y)).
///
/// Returns U ∈ [0.0, 1.0]: 0.0 for independent signals, 1.0 for identical.
/// Returns 0.0 when H(X)+H(Y) < ε (both channels constant).
///
/// This is the symmetric-uncertainty coefficient of Liu & Setiono (1996),
/// equivalent to the "normalized MI" variant used by SimpleITK's
/// `NormalizedMutualInformationFilter`.
///
/// # Errors
/// Propagates errors from [`mutual_information`] and [`marginal_entropy`].
pub fn symmetric_uncertainty(a: &[f32], b: &[f32], num_bins: usize) -> Result<f64> {
    if a.len() != b.len() {
        bail!("channel lengths differ: {} vs {}", a.len(), b.len());
    }
    if a.is_empty() {
        bail!("inputs must not be empty");
    }
    let entropies = hard_pair_entropies(a, b, num_bins)?;
    let denom = entropies.first + entropies.second;
    let mi = non_negative_information(denom - entropies.joint, "mutual information")?;
    if denom < 1e-15 {
        return Ok(0.0);
    }
    // `mi` is already checked non-negative, leaving only the upper bound.
    // `2·MI ≤ H(X) + H(Y)` because `MI ≤ min(H(X), H(Y))`, so a value above one
    // means the marginal and joint histograms disagree — the same defect
    // `non_negative_information` guards the other side of, and equally wrong to
    // present as a valid perfect-dependence answer.
    let su = 2.0 * mi / denom;
    if su > 1.0 + 1e-9 {
        bail!(
            "symmetric uncertainty evaluated to {su}, above one; 2·MI exceeds H(X) + H(Y), \
             so the entropy terms are inconsistent"
        );
    }
    Ok(su.clamp(0.0, 1.0))
}

/// Mattes mutual information (Mattes et al. 2003, IEEE TMI 22(1) §II-B).
///
/// The joint density uses a zero-order B-spline Parzen window for `fixed` and
/// a cubic B-spline window for `moving`, in ITK's
/// `MattesMutualInformationImageToImageMetricv4` bin layout (see
/// [`super::parzen`]). Each axis interval is the sample range. `num_bins`
/// counts the four padding bins, as ITK's `NumberOfHistogramBins` does.
///
/// # Errors
/// Returns an error when lengths differ, inputs are empty, a sample is not
/// finite, `num_bins < 5`, or the joint histogram exceeds its cell budget.
pub fn mutual_information_mattes<T: NumericElement>(
    fixed: &[T],
    moving: &[T],
    num_bins: usize,
) -> Result<f64> {
    mutual_information_parzen(
        fixed,
        moving,
        num_bins,
        ParzenWindow::BoxBSpline,
        ParzenWindow::CubicBSpline,
    )
}

/// Mutual information with a selectable Parzen window per channel.
///
/// [`mutual_information_mattes`] is the `(BoxBSpline, CubicBSpline)` case;
/// `(LinearBin, LinearBin)` is the bilinear soft-binning estimator this crate
/// previously exposed under the Mattes name.
///
/// # Errors
/// As [`mutual_information_mattes`], with the bin minimum of the windows.
pub fn mutual_information_parzen<T: NumericElement>(
    fixed: &[T],
    moving: &[T],
    num_bins: usize,
    fixed_window: ParzenWindow,
    moving_window: ParzenWindow,
) -> Result<f64> {
    let histogram = sample_histogram(fixed, moving, num_bins, fixed_window, moving_window)?;
    non_negative_information(histogram.mutual_information(), "Parzen mutual information")
}

/// [`mutual_information_mattes`] and its analytic gradient with respect to
/// each moving sample, `derivative[k] = ∂I/∂moving[k]` (Mattes 2003 eq. 12).
///
/// The axis intervals are held at the sample range while differentiating, as
/// ITK holds them for an iteration; the derivative of a sample at an interval
/// end is therefore one-sided. Chain this with the moving image gradient and
/// the transform Jacobian to obtain a parameter gradient. `O(samples × 4)` with
/// no per-sample allocation.
///
/// # Errors
/// As [`mutual_information_mattes`], and when `derivative.len()` differs from
/// the sample count.
pub fn mutual_information_mattes_with_derivative<T: NumericElement>(
    fixed: &[T],
    moving: &[T],
    num_bins: usize,
    derivative: &mut [f64],
) -> Result<f64> {
    if derivative.len() != moving.len() {
        bail!(
            "derivative length {} differs from sample length {}",
            derivative.len(),
            moving.len()
        );
    }
    let histogram = sample_histogram(
        fixed,
        moving,
        num_bins,
        ParzenWindow::BoxBSpline,
        ParzenWindow::CubicBSpline,
    )?;
    let value =
        non_negative_information(histogram.mutual_information(), "Mattes mutual information")?;
    let density = histogram.into_log_density();
    for ((slot, &f), &m) in derivative.iter_mut().zip(fixed).zip(moving) {
        *slot = density
            .entropy_derivatives(f.to_f64(), m.to_f64())
            .mutual_information();
    }
    Ok(value)
}

/// Validate paired samples and accumulate them into a Parzen joint histogram
/// over their sample ranges.
fn sample_histogram<T: NumericElement>(
    fixed: &[T],
    moving: &[T],
    num_bins: usize,
    fixed_window: ParzenWindow,
    moving_window: ParzenWindow,
) -> Result<ParzenJointHistogram> {
    if fixed.len() != moving.len() {
        bail!(
            "channel lengths differ: {} vs {}",
            fixed.len(),
            moving.len()
        );
    }
    if fixed.is_empty() {
        bail!("inputs must not be empty");
    }
    let range = |values: &[T]| -> Result<(f64, f64)> {
        values
            .iter()
            .try_fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                let v = v.to_f64();
                if !v.is_finite() {
                    bail!("Parzen mutual information requires finite samples");
                }
                Ok((lo.min(v), hi.max(v)))
            })
    };
    let (fixed_min, fixed_max) = range(fixed)?;
    let (moving_min, moving_max) = range(moving)?;
    let mut histogram = ParzenJointHistogram::new(
        ParzenAxis::new(fixed_window, num_bins, fixed_min, fixed_max)?,
        ParzenAxis::new(moving_window, num_bins, moving_min, moving_max)?,
    )?;
    for (&f, &m) in fixed.iter().zip(moving) {
        histogram.accumulate(f.to_f64(), m.to_f64());
    }
    Ok(histogram)
}

/// Conditional mutual information I(X;Y|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z).
///
/// Measures how much X and Y share that is NOT explained by Z.
/// I(X;Y|Z) ≥ 0 always (data processing inequality).
///
/// # Derivation
///
/// I(X;Y|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z)
///
/// # Errors
///
/// Returns an error when lengths differ, inputs are empty, `num_bins < 2`,
/// or the joint histogram size exceeds 4 194 304 entries.
pub fn conditional_mutual_information(
    x: &[f32],
    y: &[f32],
    z: &[f32],
    num_bins: usize,
) -> Result<f64> {
    if x.len() != y.len() || x.len() != z.len() {
        bail!(
            "channel lengths differ: x={} y={} z={}",
            x.len(),
            y.len(),
            z.len()
        );
    }
    if x.is_empty() {
        bail!("inputs must not be empty");
    }
    let h_xz = joint_entropy_n(&[x, z], num_bins)?;
    let h_yz = joint_entropy_n(&[y, z], num_bins)?;
    let h_xyz = joint_entropy_n(&[x, y, z], num_bins)?;
    let h_z = marginal_entropy(z, num_bins)?;
    non_negative_information(h_xz + h_yz - h_xyz - h_z, "conditional mutual information")
}

/// Interaction information (co-information) II(X;Y;Z) = I(X;Y) − I(X;Y|Z).
///
/// Measures the net effect of Z on the shared information between X and Y.
/// - II > 0: redundancy (conditioning on Z reduces I(X;Y)).
/// - II < 0: synergy (conditioning on Z increases I(X;Y)).
/// - II = 0: Z has no net effect on I(X;Y).
///
/// Unlike I(X;Y) ≥ 0, interaction information can be negative.
///
/// # Definition (McGill 1954)
///
/// II(X;Y;Z) = I(X;Y) − I(X;Y|Z)
///           = H(X) + H(Y) + H(Z) − H(X,Y) − H(X,Z) − H(Y,Z) + H(X,Y,Z)
///
/// # Errors
///
/// Returns an error when lengths differ, inputs are empty, `num_bins < 2`,
/// or the joint histogram size exceeds 4 194 304 entries.
pub fn interaction_information(x: &[f32], y: &[f32], z: &[f32], num_bins: usize) -> Result<f64> {
    if x.len() != y.len() || x.len() != z.len() {
        bail!(
            "channel lengths differ: x={} y={} z={}",
            x.len(),
            y.len(),
            z.len()
        );
    }
    if x.is_empty() {
        bail!("inputs must not be empty");
    }
    let mi_xy = mutual_information(x, y, num_bins)?;
    let cmi = conditional_mutual_information(x, y, z, num_bins)?;
    Ok(mi_xy - cmi)
}
