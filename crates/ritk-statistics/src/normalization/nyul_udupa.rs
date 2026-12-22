//! Nyúl-Udupa piecewise-linear histogram standardization.
//!
//! # Mathematical Specification
//!
//! Given K training images {I₁, …, I_K} and a set of target percentile ranks
//! P = {p₁, p₂, …, p_M} (e.g. {1, 10, 20, …, 90, 99}):
//!
//! ## Training phase (`learn_standard`)
//!
//! 1. For each training image Iₖ, compute the intensity landmarks:
//!
//!      Lₖ = [ Q(Iₖ, p₁), Q(Iₖ, p₂), …, Q(Iₖ, p_M) ]
//!
//!    where Q(I, p) is the p-th percentile of the image intensities, computed
//!    by Tyche's Hyndman–Fan type 7 linear quantile. Configured floating
//!    percentages are converted explicitly to checked unit probabilities.
//!
//! 2. Compute the standard (average) landmark vector:
//!
//!      S_j = (1/K) · Σₖ Lₖⱼ,   j = 1, …, M
//!
//! ## Transform phase (`apply`)
//!
//! For a new image I with landmarks L = [ Q(I, p₁), …, Q(I, p_M) ]:
//!
//! 1. For each voxel intensity v, find the interval [Lⱼ, Lⱼ₊₁] containing v.
//! 2. Apply piecewise-linear interpolation to map v → v':
//!
//!      v' = Sⱼ + (v − Lⱼ) · (Sⱼ₊₁ − Sⱼ) / (Lⱼ₊₁ − Lⱼ)
//!
//! 3. Values below L₁ are clamped to S₁; values above L_M are clamped to S_M.
//!
//! ## Percentile computation
//!
//! The p-th percentile (p ∈ [0, 100]) of a sorted array V of length n is
//! computed via linear interpolation:
//!
//!   rank = p / 100 · (n − 1)
//!   lo   = ⌊rank⌋,  hi = ⌈rank⌉
//! Q = V\[lo\] + (rank − lo) · (V\[hi\] − V\[lo\])
//!
//! # References
//!
//! - Nyúl, L. G., Udupa, J. K., & Zhang, X. (2000). New variants of a method
//!   of MRI scale standardization. *IEEE Trans. Med. Imaging*, 19(2), 143–150.

use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::tensor::Backend;
use ritk_image::Image as NativeImage;
use ritk_image::Image;
use ritk_tensor_ops::native as tensor_ops;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};
use tyche_core::statistics::{CheckedMean, OrderError, SortedSample, UnitProbability};

// ── Piecewise-Linear Mapping ──────────────────────────────────────────────────

/// Apply piecewise-linear mapping from `source_landmarks` to `target_landmarks`.
///
/// Values below `source_landmarks[0]` clamp to `target_landmarks[0]`.
/// Values above `source_landmarks[last]` clamp to `target_landmarks[last]`.
/// Within each interval \[Lⱼ, Lⱼ₊₁\], linearly interpolates to \[Sⱼ, Sⱼ₊₁\].
#[inline]
fn piecewise_linear_map(value: f32, source_landmarks: &[f32], target_landmarks: &[f32]) -> f32 {
    debug_assert_eq!(source_landmarks.len(), target_landmarks.len());
    let m = source_landmarks.len();

    // Clamp below first landmark.
    if value <= source_landmarks[0] {
        return target_landmarks[0];
    }
    // Clamp above last landmark.
    if value >= source_landmarks[m - 1] {
        return target_landmarks[m - 1];
    }

    // Find the interval [Lⱼ, Lⱼ₊₁] containing value via linear scan.
    // For typical landmark counts (≤ 11 entries), linear scan is faster
    // than binary search due to branch prediction and cache locality.
    for j in 0..m - 1 {
        if value <= source_landmarks[j + 1] {
            let denom = source_landmarks[j + 1] - source_landmarks[j];
            if denom.abs() < f32::EPSILON {
                // Degenerate interval: source landmarks coincide.
                return target_landmarks[j];
            }
            let t = (value - source_landmarks[j]) / denom;
            return target_landmarks[j] + t * (target_landmarks[j + 1] - target_landmarks[j]);
        }
    }

    // Fallback (unreachable for well-formed inputs).
    target_landmarks[m - 1]
}

// ── Nyúl-Udupa Normalizer ─────────────────────────────────────────────────────

/// Nyúl-Udupa piecewise-linear histogram standardization normalizer.
///
/// Two-phase normalizer:
/// 1. **Training** (`learn_standard`): learns average intensity landmarks from
///    a set of training images.
/// 2. **Application** (`apply`): maps a new image's intensity landmarks to the
///    learned standard via piecewise-linear interpolation.
///
/// # Reference
/// Nyúl, L. G., Udupa, J. K., & Zhang, X. (2000). New variants of a method
/// of MRI scale standardization. *IEEE Trans. Med. Imaging*, 19(2), 143–150.
pub struct NyulUdupaNormalizer {
    /// Percentile ranks used as landmarks (values in \[0, 100\]).
    /// Default: \[1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99\].
    pub percentiles: Vec<f64>,
    /// Learned standard landmark intensities.
    /// `None` before `learn_standard` has been called.
    pub standard_landmarks: Option<Vec<f32>>,
}

impl NyulUdupaNormalizer {
    /// Create a normalizer with default percentile landmarks
    /// \[1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99\].
    pub fn new() -> Self {
        Self {
            percentiles: vec![
                1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 99.0,
            ],
            standard_landmarks: None,
        }
    }

    /// Create a normalizer with custom percentile landmarks.
    ///
    /// # Arguments
    /// * `percentiles` – Percentile ranks in \[0, 100\], must be sorted in
    ///   strictly ascending order with at least 2 entries. Range and finite-value
    ///   validation is performed when learning or applying landmarks; percentages
    ///   outside the documented range are not clipped to endpoint observations.
    ///
    /// # Panics
    /// Panics if `percentiles` has fewer than 2 entries or is not strictly ascending.
    pub fn with_percentiles(percentiles: Vec<f64>) -> Self {
        assert!(
            percentiles.len() >= 2,
            "at least 2 percentile landmarks required, got {}",
            percentiles.len()
        );
        for i in 1..percentiles.len() {
            assert!(
                percentiles[i] > percentiles[i - 1],
                "percentiles must be strictly ascending: p[{}]={} <= p[{}]={}",
                i,
                percentiles[i],
                i - 1,
                percentiles[i - 1]
            );
        }
        Self {
            percentiles,
            standard_landmarks: None,
        }
    }

    /// Learn the standard intensity landmarks by averaging per-image landmarks
    /// across all training images.
    ///
    /// # Algorithm
    /// For each image Iₖ:
    /// 1. Extract voxel intensities and sort.
    /// 2. Compute landmarks Lₖ = \[Q(Iₖ, p₁), …, Q(Iₖ, p_M)\].
    ///
    /// Standard landmarks: Sⱼ = (1/K) · Σₖ Lₖⱼ.
    ///
    /// # Panics
    /// Panics if `images` is empty, a training image is empty or nonfinite,
    /// or a configured percentile is outside the finite range `[0, 100]`.
    pub fn learn_standard<B, const D: usize>(&mut self, images: &[&Image<f32, B, D>])
    where
        B: Backend + Default,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        assert!(!images.is_empty(), "at least one training image required");
        self.learn_from_value_sets(images.iter().map(|image| extract_vec_infallible(*image).0))
            .expect("Nyul-Udupa training requires finite nonempty data and valid percentiles");
    }

    /// Coeus-native sister of [`NyulUdupaNormalizer::learn_standard`].
    ///
    /// # Errors
    /// Returns an error when any training tensor is not host-addressable or
    /// contiguous, a training image is empty/nonfinite, or a percentile
    /// is outside the finite range `[0, 100]`.
    ///
    /// # Panics
    /// Panics if `images` is empty.
    pub fn learn_standard_native<B, const D: usize>(
        &mut self,
        images: &[&NativeImage<f32, B, D>],
    ) -> anyhow::Result<()>
    where
        B: ComputeBackend,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        assert!(!images.is_empty(), "at least one training image required");
        let mut value_sets = Vec::with_capacity(images.len());
        for image in images {
            let (vals, _) = tensor_ops::extract_image_vec(image)?;
            value_sets.push(vals);
        }
        self.learn_from_value_sets(value_sets)
    }

    /// Learn standard landmarks from per-image voxel buffers (shared host core).
    ///
    /// `Sⱼ = (1/K) · Σₖ Q(Iₖ, pⱼ)` over the training set. Each buffer is sorted
    /// in place before percentile extraction.
    fn learn_from_value_sets<I>(&mut self, value_sets: I) -> anyhow::Result<()>
    where
        I: IntoIterator<Item = Vec<f32>>,
    {
        let probabilities = self
            .percentiles
            .iter()
            .map(|&percent| UnitProbability::from_percent(percent))
            .collect::<Result<Vec<_>, _>>()?;
        let mut means = vec![CheckedMean::<f64>::new(); probabilities.len()];
        let mut saw_image = false;
        for mut values in value_sets {
            crate::sort_floats(&mut values);
            let sample = SortedSample::new(&values)?;
            for (mean, &probability) in means.iter_mut().zip(&probabilities) {
                mean.update(f64::from(sample.linear_quantile_f64(probability)))?;
            }
            saw_image = true;
        }

        assert!(saw_image, "at least one training image required");
        let landmarks = means
            .iter()
            .map(|mean| mean.mean().map(|value| value as f32))
            .collect::<Result<Vec<_>, _>>()?;
        self.standard_landmarks = Some(landmarks);
        Ok(())
    }

    /// Apply the learned piecewise-linear mapping to a new image.
    ///
    /// Computes the input image's own landmarks, then maps each voxel intensity
    /// from the input landmark space to the standard landmark space via
    /// piecewise-linear interpolation.
    ///
    /// # Errors
    /// Returns `Err` if `learn_standard` has not been called (i.e.
    /// `standard_landmarks` is `None`), the input is empty/nonfinite, or a
    /// configured percentile is outside the finite range `[0, 100]`.
    ///
    /// # Spatial metadata
    /// The output image preserves origin, spacing, and direction from the input.
    pub fn apply<B, const D: usize>(
        &self,
        image: &Image<f32, B, D>,
    ) -> anyhow::Result<Image<f32, B, D>>
    where
        B: Backend + Default,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        let (mut values, dims) = extract_vec_infallible(image);
        self.transform_values(&mut values)?;
        Ok(rebuild(values, dims, image))
    }

    /// Coeus-native sister of [`NyulUdupaNormalizer::apply`].
    ///
    /// # Errors
    /// Returns an error when `learn_standard`/`learn_standard_native` has not
    /// run, input is empty/nonfinite, a percentile is invalid, the tensor
    /// is not host-addressable/contiguous, or rebuild validation fails.
    pub fn apply_native<B, const D: usize>(
        &self,
        image: &NativeImage<f32, B, D>,
    ) -> anyhow::Result<NativeImage<f32, B, D>>
    where
        B: ComputeBackend + Default,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        let (mut values, dims) = tensor_ops::extract_image_vec(image)?;
        self.transform_values(&mut values)?;
        tensor_ops::rebuild_image(values, dims, image, &B::default())
    }

    /// Map `values` from their own landmark space to the learned standard
    /// (shared host core).
    ///
    /// # Errors
    /// Returns an error when the standard landmarks have not been learned,
    /// input data is empty/nonfinite, or a configured percentile is invalid.
    fn transform_values(&self, values: &mut [f32]) -> anyhow::Result<()> {
        let standard = self.standard_landmarks.as_ref().ok_or_else(|| {
            anyhow::anyhow!("standard landmarks not learned; call learn_standard before apply")
        })?;

        let mut sorted = values.to_vec();
        crate::sort_floats(&mut sorted);

        let sample = SortedSample::new(&sorted)?;
        let source_landmarks: Vec<f32> = self
            .percentiles
            .iter()
            .map(|&percent| Ok(sample.linear_quantile_f64(UnitProbability::from_percent(percent)?)))
            .collect::<Result<_, OrderError>>()?;

        for value in values.iter_mut() {
            *value = piecewise_linear_map(*value, &source_landmarks, standard);
        }
        Ok(())
    }
}

impl Default for NyulUdupaNormalizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "tests_nyul_udupa.rs"]
mod tests_nyul_udupa;
