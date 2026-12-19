//! Shannon entropy estimators with shared Tyche hard-assignment binning.
//!
//! Hard estimators reject nonfinite data; a constant channel is a point
//! mass. All estimates use nats. Soft MI retains its separate binning law.

use anyhow::Result;
use tyche_core::statistics::information::{
    entropy_from_probabilities, hard_entropy, hard_histogram,
};

/// Return `(min, max)` of a non-empty `f32` slice.
///
/// Both values equal 0.0 when `data` is empty (caller must validate length).
#[inline]
pub(super) fn min_max(data: &[f32]) -> (f32, f32) {
    data.iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
            (mn.min(v), mx.max(v))
        })
}

/// Entropy of a normalized histogram.
pub(crate) fn entropy_from_hist(hist: &[f64]) -> Result<f64> {
    Ok(entropy_from_probabilities(hist)?)
}

/// Marginal Shannon entropy in nats.
/// Rejects empty samples, nonfinite values and invalid bin counts.
pub fn marginal_entropy(data: &[f32], num_bins: usize) -> Result<f64> {
    Ok(hard_entropy(&[data], num_bins)?)
}

/// Joint Shannon entropy in nats.
/// Rejects mismatched lengths, empty or nonfinite samples and invalid bin counts.
pub fn joint_entropy(a: &[f32], b: &[f32], num_bins: usize) -> Result<f64> {
    Ok(hard_entropy(&[a, b], num_bins)?)
}

/// Normalized row-major joint histogram (last channel varies fastest).
/// Rejects nonfinite values, invalid shapes and more than 4_194_304 cells.
pub fn build_joint_hist_n(channels: &[&[f32]], num_bins: usize) -> Result<Vec<f64>> {
    Ok(hard_histogram(channels, num_bins)?)
}

/// Joint Shannon entropy of N channels in nats.
pub fn joint_entropy_n(channels: &[&[f32]], num_bins: usize) -> Result<f64> {
    Ok(hard_entropy(channels, num_bins)?)
}

/// Marginalize an N-dimensional histogram by summing over a specified axis.
/// The resulting histogram has N-1 dimensions.
pub fn marginalize_hist(
    hist: &[f64],
    num_bins: usize,
    current_n: usize,
    axis_to_drop: usize,
) -> Vec<f64> {
    let out_size = num_bins.pow((current_n - 1) as u32);
    let mut out = vec![0.0_f64; out_size];

    for (idx, &p) in hist.iter().enumerate() {
        if p == 0.0 {
            continue;
        }

        let mut out_idx = 0;
        let mut out_multiplier = 1;
        let mut temp_idx = idx;

        for d in (0..current_n).rev() {
            let coord = temp_idx % num_bins;
            temp_idx /= num_bins;

            if d != axis_to_drop {
                out_idx += coord * out_multiplier;
                out_multiplier *= num_bins;
            }
        }
        out[out_idx] += p;
    }
    out
}
