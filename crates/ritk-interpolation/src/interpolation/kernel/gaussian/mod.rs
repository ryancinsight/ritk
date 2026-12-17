//! Gaussian and label-Gaussian interpolation (ITK
//! `GaussianInterpolateImageFunction` and
//! `LabelImageGaussianInterpolateImageFunction`).
//!
//! Both weight the voxels within `alpha` sigmas of the query point by the
//! Gaussian mass over each voxel's footprint (see [`kernel`]). The Gaussian
//! interpolator returns the normalised weighted mean
//! `Σ w_i f_i / Σ w_i`; the label interpolator returns the label whose summed
//! weight is largest, so it never invents a label that is not in the window.
//!
//! Sigma is physical (an aequitas [`Length`] per axis, ADR 0074) and is
//! converted to voxels once at construction with the image's spacing, as
//! ITK's `ComputeBoundingBox` does with `GetSpacing()`. ITK's defaults are
//! sigma = 1 (physical) and alpha = 1.

pub(crate) mod kernel;

use aequitas::systems::si::quantities::Length;
use coeus_core::{Backend, CpuAddressableStorage};
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;
use ritk_spatial::Spacing;

use crate::interpolation::shared::zero_extent_output;
pub use kernel::InvalidGaussianInterpolation;
use kernel::{GaussianKernel, GaussianReduce, GaussianTaps};

/// Gaussian interpolator for `D`-dimensional images (ITK
/// `GaussianInterpolateImageFunction`).
///
/// Returns `Σ w_i f_i / Σ w_i` over the voxels within `alpha · sigma` of the
/// query. Voxels outside the image are not extended: the weights of the
/// in-image voxels are renormalised, as in ITK. A query with no voxel inside
/// its window, or with a non-finite coordinate, returns `0.0` (the
/// `ResampleImageFilter` default pixel value).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianInterpolator<const D: usize> {
    kernel: GaussianKernel<D>,
}

/// Label-image Gaussian interpolator for `D`-dimensional images (ITK
/// `LabelImageGaussianInterpolateImageFunction`).
///
/// Sums the Gaussian weights of each label in the window and returns the label
/// with the largest sum. Ties go to the label whose running sum first reached
/// the maximum in raster order (x fastest), as ITK's strict `wtest > wmax`
/// update does. A query with no voxel inside its window returns `0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelGaussianInterpolator<const D: usize> {
    kernel: GaussianKernel<D>,
}

macro_rules! gaussian_constructor {
    ($ty:ident) => {
        impl<const D: usize> $ty<D> {
            /// Build the interpolator for an image with the given `spacing`.
            ///
            /// `sigma` is the physical standard deviation per tensor axis, in
            /// the image's spacing order (`Image::spacing()`), and `alpha` is
            /// the cutoff distance in sigmas. Both are converted to voxels
            /// once here, so `spacing` must be the spacing of the image passed
            /// to `interpolate`.
            ///
            /// # Errors
            ///
            /// Returns [`InvalidGaussianInterpolation`] unless every sigma and
            /// `alpha` is finite and `> 0` (no silent disable, #1618).
            pub fn new(
                sigma: [Length; D],
                alpha: f64,
                spacing: &Spacing<D>,
            ) -> Result<Self, InvalidGaussianInterpolation> {
                Ok(Self {
                    kernel: GaussianKernel::new(sigma, alpha, spacing)?,
                })
            }
        }
    };
}

gaussian_constructor!(GaussianInterpolator);
gaussian_constructor!(LabelGaussianInterpolator);

/// Normalised weighted mean (ITK `sum_me / sum_m`).
#[derive(Default)]
struct WeightedMean {
    sum_value: f64,
    sum_weight: f64,
}

impl GaussianReduce for WeightedMean {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn add(&mut self, value: f32, weight: f64) {
        self.sum_value += f64::from(value) * weight;
        self.sum_weight += weight;
    }

    fn finish(&self) -> f32 {
        if self.sum_weight > 0.0 {
            (self.sum_value / self.sum_weight) as f32
        } else {
            0.0
        }
    }
}

/// Per-label weight sums with ITK's running maximum.
#[derive(Default)]
struct LabelVote {
    /// `(label bits, summed weight)`; `-0.0` is stored as `0.0`.
    sums: Vec<(u32, f64)>,
    best_weight: f64,
    best_label: f32,
}

impl GaussianReduce for LabelVote {
    fn reset(&mut self) {
        self.sums.clear();
        self.best_weight = 0.0;
        self.best_label = 0.0;
    }

    fn add(&mut self, value: f32, weight: f64) {
        let label = if value == 0.0 { 0.0f32 } else { value };
        let bits = label.to_bits();
        let sum = match self.sums.iter_mut().find(|(key, _)| *key == bits) {
            Some((_, sum)) => {
                *sum += weight;
                *sum
            }
            None => {
                self.sums.push((bits, weight));
                weight
            }
        };
        if sum > self.best_weight {
            self.best_weight = sum;
            self.best_label = label;
        }
    }

    fn finish(&self) -> f32 {
        self.best_label
    }
}

fn interpolate_with<B, R, const D: usize>(
    kernel: &GaussianKernel<D>,
    data: &Tensor<f32, B>,
    indices: Tensor<f32, B>,
    mut reduce: R,
) -> Tensor<f32, B>
where
    B: Backend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    R: GaussianReduce,
{
    let shape: [usize; D] = data.shape().try_into().unwrap_or_else(|_| {
        panic!(
            "Gaussian interpolator of rank {D} given a rank-{} image",
            data.shape().len()
        )
    });
    let idx_shape = indices.shape();
    assert_eq!(idx_shape.len(), 2, "indices must be a 2D tensor [N, rank]");
    assert_eq!(idx_shape[1], D, "indices rank must match data rank");
    let n_points = idx_shape[0];
    if let Some(background) = zero_extent_output(&shape, n_points) {
        return background;
    }

    let data = data
        .to_contiguous()
        .expect("interpolation requires host-accessible tensors");
    let indices = indices
        .to_contiguous()
        .expect("interpolation requires host-accessible tensors");
    let mut taps = GaussianTaps::<D>::new();
    let results: Vec<f32> = indices
        .as_slice()
        .chunks_exact(D)
        .map(|index| {
            taps.reduce(kernel, data.as_slice(), &shape, index, &mut reduce);
            reduce.finish()
        })
        .collect();
    Tensor::from_slice([n_points], &results)
        .expect("interpolation output length matches point count")
}

impl<B, const D: usize> Interpolator<B> for GaussianInterpolator<D>
where
    B: Backend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    fn interpolate(&self, data: &Tensor<f32, B>, indices: Tensor<f32, B>) -> Tensor<f32, B> {
        interpolate_with(&self.kernel, data, indices, WeightedMean::default())
    }
}

impl<B, const D: usize> Interpolator<B> for LabelGaussianInterpolator<D>
where
    B: Backend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    fn interpolate(&self, data: &Tensor<f32, B>, indices: Tensor<f32, B>) -> Tensor<f32, B> {
        interpolate_with(&self.kernel, data, indices, LabelVote::default())
    }
}
