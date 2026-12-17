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
mod reduce;

use aequitas::systems::si::quantities::Length;
use coeus_core::{Backend, CpuAddressableStorage};
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;
use ritk_spatial::Spacing;

use crate::interpolation::shared::zero_extent_output;
pub use kernel::InvalidGaussianInterpolation;
use kernel::{GaussianAccumulate, GaussianKernel, GaussianTaps};
pub use reduce::{GaussianReduce, LabelVote, WeightedMean};

/// Gaussian interpolator for `D`-dimensional images, generic over the
/// reduction `R` of the weighted window as ITK's two Gaussian image functions
/// differ only in it (compare [`WindowedSincInterpolator<A, W>`] and its
/// window).
///
/// * [`WeightedMean`] (default, ITK `GaussianInterpolateImageFunction`)
///   returns `Σ w_i f_i / Σ w_i` over the voxels within `alpha · sigma` of the
///   query.
/// * [`LabelVote`] ([`LabelGaussianInterpolator`], ITK
///   `LabelImageGaussianInterpolateImageFunction`) sums the weights of each
///   label and returns the label with the largest sum.
///
/// Voxels outside the image are not extended: only in-image voxels are
/// weighted, as in ITK. A query with no voxel inside its window, or with a
/// non-finite coordinate, returns `0.0` (the `ResampleImageFilter` default
/// pixel value).
///
/// A bare `GaussianInterpolator::new(..)` leaves `R` to inference, which does
/// not use the default; write `GaussianInterpolator::<D>::new(..)`.
///
/// [`WindowedSincInterpolator<A, W>`]: crate::interpolation::WindowedSincInterpolator
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianInterpolator<const D: usize, R: GaussianReduce = WeightedMean> {
    kernel: GaussianKernel<D>,
    reduction: R,
}

/// Label-image Gaussian interpolator (ITK
/// `LabelImageGaussianInterpolateImageFunction`): returns the label with the
/// largest Gaussian-weighted vote, so it never invents a label that is not in
/// the window.
pub type LabelGaussianInterpolator<const D: usize> = GaussianInterpolator<D, LabelVote>;

impl<const D: usize, R: GaussianReduce> GaussianInterpolator<D, R> {
    /// Build the interpolator for an image with the given `spacing`.
    ///
    /// `sigma` is the physical standard deviation per tensor axis, in the
    /// image's spacing order (`Image::spacing()`), and `alpha` is the cutoff
    /// distance in sigmas. Both are converted to voxels once here, so
    /// `spacing` must be the spacing of the image passed to `interpolate`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidGaussianInterpolation`] unless every sigma and `alpha`
    /// is finite and `> 0` (no silent disable, #1618).
    pub fn new(
        sigma: [Length; D],
        alpha: f64,
        spacing: &Spacing<D>,
    ) -> Result<Self, InvalidGaussianInterpolation> {
        Ok(Self {
            kernel: GaussianKernel::new(sigma, alpha, spacing)?,
            reduction: R::default(),
        })
    }

    /// The reduction of the weighted window.
    pub fn reduction(&self) -> R {
        self.reduction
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
    R: GaussianAccumulate,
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

impl<B, const D: usize, R: GaussianReduce> Interpolator<B> for GaussianInterpolator<D, R>
where
    B: Backend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    fn interpolate(&self, data: &Tensor<f32, B>, indices: Tensor<f32, B>) -> Tensor<f32, B> {
        interpolate_with(&self.kernel, data, indices, R::Accumulator::default())
    }
}
