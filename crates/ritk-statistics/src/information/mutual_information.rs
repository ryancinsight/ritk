//! Mutual information estimators via histogram binning.
//!
//! # Definitions
//!
//! I(X;Y) = H(X) + H(Y) − H(X,Y)   (Shannon 1948)
//!
//! NMI(X,Y) = (H(X) + H(Y)) / H(X,Y)   (Studholme et al. 1999)
//!
//! I_mattes(X;Y) = bilinear soft-binning MI   (Mattes et al. 2003)
//!
//! I(X;Y|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z)   (conditional MI)
//!
//! II(X;Y;Z) = I(X;Y) − I(X;Y|Z)   (interaction information, Mcgill 1954)
//!           = I(X;Y) + I(X;Z) − I(X;Y,Z) (equivalent formulation)

use anyhow::{bail, Result};

use super::entropy::{joint_entropy_n, marginal_entropy, min_max};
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

/// Bilinear soft-assignment mutual information (Mattes et al. 2003).
///
/// Each sample distributes probability weight to the 4 neighboring histogram
/// cells via bilinear interpolation instead of hard nearest-bin assignment.
/// Soft-binning produces smoother gradients for image registration at the
/// cost of ~4× more histogram updates per sample.
///
/// Rounding noise around zero is collapsed to zero; a larger negative is an
/// error because it indicates inconsistent entropy terms.
///
/// # Errors
/// Returns an error when lengths differ, `a` is empty, or `num_bins < 2`.
pub fn mutual_information_mattes(a: &[f32], b: &[f32], num_bins: usize) -> Result<f64> {
    if a.len() != b.len() {
        bail!("channel lengths differ: {} vs {}", a.len(), b.len());
    }
    if a.is_empty() {
        bail!("inputs must not be empty");
    }
    if num_bins < 2 {
        bail!("num_bins must be >= 2, got {}", num_bins);
    }
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        bail!("soft mutual information requires finite samples");
    }
    let n = a.len();
    let (a_min, a_max) = min_max(a);
    let (b_min, b_max) = min_max(b);
    let a_range = if (f64::from(a_max) - f64::from(a_min)).abs() < f64::from(f32::EPSILON) {
        1.0_f64
    } else {
        f64::from(a_max) - f64::from(a_min)
    };
    let b_range = if (f64::from(b_max) - f64::from(b_min)).abs() < f64::from(f32::EPSILON) {
        1.0_f64
    } else {
        f64::from(b_max) - f64::from(b_min)
    };
    let scale_a = (num_bins - 1) as f64 / a_range;
    let scale_b = (num_bins - 1) as f64 / b_range;
    let total = n as f64;

    let cells = num_bins
        .checked_mul(num_bins)
        .filter(|&count| count <= tyche_core::statistics::information::MAX_HISTOGRAM_CELLS)
        .ok_or_else(|| anyhow::anyhow!("soft joint histogram exceeds 4_194_304 cells"))?;
    let mut joint = vec![0.0_f64; cells];
    let mut hist_a = vec![0.0_f64; num_bins];
    let mut hist_b = vec![0.0_f64; num_bins];

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let fa = ((ai as f64 - a_min as f64) * scale_a).clamp(0.0, (num_bins - 1) as f64);
        let fb = ((bi as f64 - b_min as f64) * scale_b).clamp(0.0, (num_bins - 1) as f64);
        let ia = fa.floor() as usize;
        let ib = fb.floor() as usize;
        let wa1 = fa - ia as f64;
        let wb1 = fb - ib as f64;
        let wa0 = 1.0 - wa1;
        let wb0 = 1.0 - wb1;
        let ia1 = (ia + 1).min(num_bins - 1);
        let ib1 = (ib + 1).min(num_bins - 1);
        joint[ia * num_bins + ib] += wa0 * wb0;
        joint[ia * num_bins + ib1] += wa0 * wb1;
        joint[ia1 * num_bins + ib] += wa1 * wb0;
        joint[ia1 * num_bins + ib1] += wa1 * wb1;
        hist_a[ia] += wa0;
        hist_a[ia1] += wa1;
        hist_b[ib] += wb0;
        hist_b[ib1] += wb1;
    }

    for v in joint.iter_mut() {
        *v /= total;
    }
    for v in hist_a.iter_mut() {
        *v /= total;
    }
    for v in hist_b.iter_mut() {
        *v /= total;
    }

    let h_a: f64 = hist_a
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let h_b: f64 = hist_b
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    let h_ab: f64 = joint
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    non_negative_information(h_a + h_b - h_ab, "Mattes mutual information")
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
