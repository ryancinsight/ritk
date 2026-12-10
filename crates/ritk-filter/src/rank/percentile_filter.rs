//! Sliding-window percentile filter (see [`PercentileFilter`]).

use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_morphology::StructuringElement;
use ritk_tensor_ops::{extract_vec, rebuild};
use std::borrow::Cow;

use super::kernel::neighborhood_rank_3d;

/// Sliding-window percentile filter for 3-D volumes.
///
/// Replaces each voxel with the element at the requested percentile of its
/// structuring-element neighbourhood. Constructed from a percentile
/// `p ∈ [0, 100]` and a [`StructuringElement`] (typically `cube(r)`,
/// `cross(r)`, or `ball(r)`).
///
/// # Validation
/// The percentile must be in `[0, 100]`. A percentile outside this range
/// returns an `Err` from [`apply`](Self::apply).
#[derive(Clone, Debug)]
pub struct PercentileFilter {
    /// Percentile in `[0, 100]`.
    percentile: f32,
    /// Structuring element defining the neighbourhood.
    se: StructuringElement,
}

impl PercentileFilter {
    /// Construct a percentile filter with a cube SE of half-width `radius`.
    ///
    /// Equivalent to `scipy.ndimage.percentile_filter(input, percentile, size)`
    /// with `size = 2 * radius + 1` and a cubic footprint.
    #[inline]
    pub fn new(percentile: f32, radius: usize) -> Self {
        Self::with_structuring_element(percentile, StructuringElement::cube(radius))
    }

    /// Construct a percentile filter with a cube SE.
    #[inline]
    pub fn cube(percentile: f32, radius: usize) -> Self {
        Self::new(percentile, radius)
    }

    /// Construct a percentile filter with a cross SE.
    #[inline]
    pub fn cross(percentile: f32, radius: usize) -> Self {
        Self::with_structuring_element(percentile, StructuringElement::cross(radius))
    }

    /// Construct a percentile filter with a ball SE.
    #[inline]
    pub fn ball(percentile: f32, radius: usize) -> Self {
        Self::with_structuring_element(percentile, StructuringElement::ball(radius))
    }

    /// Construct a percentile filter from an explicit SE.
    ///
    /// The percentile must be in `[0, 100]`; an out-of-range value is
    /// rejected at [`apply`](Self::apply) time.
    #[inline]
    pub fn with_structuring_element(percentile: f32, se: StructuringElement) -> Self {
        Self { percentile, se }
    }

    /// Percentile in `[0, 100]`.
    #[inline]
    pub const fn percentile(&self) -> f32 {
        self.percentile
    }

    /// Structuring element reference.
    #[inline]
    pub fn structuring_element(&self) -> &StructuringElement {
        &self.se
    }

    /// Apply the percentile filter to a 3-D image.
    ///
    /// # Zero-copy fast path
    /// For a single-offset SE (only `radius = 0` produces this), the filter
    /// is the identity and the input is returned as `Cow::Borrowed(image)`.
    /// All other cases produce a freshly allocated `Image`.
    ///
    /// # Errors
    /// Returns `Err` if the percentile is not in `[0, 100]` or the tensor
    /// data cannot be cast to `f32`.
    pub fn apply<'a, B: Backend>(
        &self,
        image: &'a Image<f32, B, 3>,
    ) -> anyhow::Result<Cow<'a, Image<f32, B, 3>>> {
        if !(0.0..=100.0).contains(&self.percentile) || self.percentile.is_nan() {
            return Err(anyhow::anyhow!(
                "PercentileFilter: percentile must be in [0, 100], got {}",
                self.percentile
            ));
        }

        // Identity fast path: radius = 0 → SE = {(0,0,0)} → output = input.
        if self.se.is_empty() || self.se.len() == 1 {
            return Ok(Cow::Borrowed(image));
        }

        let rank_idx = percentile_rank(self.percentile, self.se.len());

        let (vals, shape) = extract_vec(image)?;
        let result = neighborhood_rank_3d(&vals, shape, rank_idx, self.se.offsets());
        Ok(Cow::Owned(rebuild(result, shape, image)))
    }
}

/// Map a percentile `p ∈ [0, 100]` to a rank index `k ∈ [0, n)` over a
/// neighbourhood of `n ≥ 1` samples.
///
/// Uses the `scipy.ndimage.percentile_filter` rule
/// (`scipy/ndimage/_filters.py`, `_rank_filter`):
/// `k = int(n · p / 100)` evaluated in `f64`, with `p = 100` mapped to
/// `n − 1`. The result is additionally clamped to `n − 1`. For `p = 50` this
/// is index `n / 2`, the same element [`crate::MedianFilter`] selects (the
/// upper median when `n` is even).
#[inline]
pub(crate) fn percentile_rank(percentile: f32, n: usize) -> usize {
    debug_assert!(n > 0, "percentile_rank: empty neighbourhood");
    let last = n.saturating_sub(1);
    let p = f64::from(percentile);
    if p >= 100.0 {
        return last;
    }
    // p ∈ [0, 100) is validated by the caller, so n·p/100 ∈ [0, n).
    let k = (n as f64 * p / 100.0) as usize;
    k.min(last)
}
