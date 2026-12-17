//! Box-integrated Gaussian weights shared by the Gaussian and label-Gaussian
//! interpolators.
//!
//! Follows ITK `itkGaussianInterpolateImageFunction.hxx`
//! (`ComputeBoundingBox`, `ComputeInterpolationRegion`,
//! `ComputeErrorFunctionArray`). For a continuous index `c` on an axis with
//! voxel sigma `σ = sigma / spacing`, scaling `s = 1 / (√2 σ)` and cutoff
//! `r = α σ` (all in voxels):
//!
//! ```text
//! taps    i ∈ [max(0, ⌊c + ½ − r⌋), min(n, ⌈c + ½ + r⌉))
//! weight  w_i = erf((i + ½ − c) s) − erf((i − ½ − c) s)
//! ```
//!
//! `w_i` is twice the Gaussian mass over voxel `i`'s footprint
//! `[i − ½, i + ½]`; a sample's weight is the product of its axis weights.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use eunomia::FloatElement;
use ritk_spatial::Spacing;

/// A Gaussian interpolator parameter that is zero, negative or not finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InvalidGaussianInterpolation {
    /// The sigma of tensor axis `axis`, in millimetres, is not finite and
    /// `> 0`, or is so small against the spacing that its voxel value is not.
    Sigma {
        /// Tensor axis (the image's spacing order).
        axis: usize,
        /// The rejected sigma in millimetres.
        millimetres: f64,
    },
    /// The cutoff `alpha` (in sigmas) is not finite and `> 0`.
    Alpha(f64),
}

impl std::fmt::Display for InvalidGaussianInterpolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sigma { axis, millimetres } => write!(
                f,
                "Gaussian interpolation sigma on axis {axis} must be finite and > 0, got {millimetres} mm"
            ),
            Self::Alpha(alpha) => write!(
                f,
                "Gaussian interpolation cutoff alpha must be finite and > 0, got {alpha}"
            ),
        }
    }
}

impl std::error::Error for InvalidGaussianInterpolation {}

/// Per-axis Gaussian scaling and cutoff in voxel units, in tensor axis order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GaussianKernel<const D: usize> {
    /// `1 / (√2 σ_voxel)` (ITK `m_ScalingFactor`).
    scaling: [f64; D],
    /// `α σ_voxel` (ITK `m_CutOffDistance`).
    cutoff: [f64; D],
}

impl<const D: usize> GaussianKernel<D> {
    /// Convert a physical sigma per axis and the cutoff `alpha` (in sigmas)
    /// to voxel units once, with the image's `spacing` (millimetres, tensor
    /// order).
    pub(crate) fn new(
        sigma: [Length; D],
        alpha: f64,
        spacing: &Spacing<D>,
    ) -> Result<Self, InvalidGaussianInterpolation> {
        if !(alpha.is_finite() && alpha > 0.0) {
            return Err(InvalidGaussianInterpolation::Alpha(alpha));
        }
        let mut scaling = [0.0; D];
        let mut cutoff = [0.0; D];
        for axis in 0..D {
            let millimetres = sigma[axis].in_unit::<Millimeter>();
            let voxels = millimetres / spacing[axis];
            let scale = 1.0 / (std::f64::consts::SQRT_2 * voxels);
            let reach = voxels * alpha;
            let valid = millimetres.is_finite()
                && millimetres > 0.0
                && voxels.is_finite()
                && voxels > 0.0
                && scale.is_finite()
                && reach.is_finite();
            if !valid {
                return Err(InvalidGaussianInterpolation::Sigma { axis, millimetres });
            }
            scaling[axis] = scale;
            cutoff[axis] = reach;
        }
        Ok(Self { scaling, cutoff })
    }

    /// Fill `weights` with the erf-difference weights of tensor `axis` for
    /// continuous index `c` on an axis of `n` samples; return the first tap's
    /// index. `weights` is left empty when no voxel lies within the cutoff or
    /// `c` is not finite.
    pub(crate) fn axis_weights(
        &self,
        axis: usize,
        c: f64,
        n: usize,
        weights: &mut Vec<f64>,
    ) -> usize {
        weights.clear();
        if !c.is_finite() {
            return 0;
        }
        // Saturating float-to-int casts keep far-away coordinates in range.
        let begin = ((c + 0.5 - self.cutoff[axis]).floor() as i64).max(0);
        let end = ((c + 0.5 + self.cutoff[axis]).ceil() as i64).min(n as i64);
        if begin >= end {
            return 0;
        }
        let scale = self.scaling[axis];
        let mut t = (begin as f64 - 0.5 - c) * scale;
        let mut e_last = FloatElement::erf(t);
        for _ in begin..end {
            t += scale;
            let e_now = FloatElement::erf(t);
            weights.push(e_now - e_last);
            e_last = e_now;
        }
        begin as usize
    }
}

/// Accumulator of the weighted samples inside the Gaussian window. Nominally
/// `pub` only so the sealed `GaussianReduce` can name it; the module
/// is crate-private.
pub trait GaussianAccumulate: Default {
    /// Forget the previous point's samples.
    fn reset(&mut self);
    /// Add sample `value` with weight `weight`, in ITK's raster order.
    fn add(&mut self, value: f32, weight: f64);
    /// The interpolated value.
    fn finish(&self) -> f32;
}

/// Reusable per-axis weight buffers for one `interpolate` call.
pub(crate) struct GaussianTaps<const D: usize> {
    weights: [Vec<f64>; D],
    begin: [usize; D],
}

impl<const D: usize> GaussianTaps<D> {
    pub(crate) fn new() -> Self {
        Self {
            weights: std::array::from_fn(|_| Vec::new()),
            begin: [0; D],
        }
    }

    /// Feed every sample in the window around `index` (columns innermost
    /// first, `[x, y, z]`) to `reduce`, x fastest as ITK's
    /// `ImageRegionConstIteratorWithIndex` visits them.
    pub(crate) fn reduce<R: GaussianAccumulate>(
        &mut self,
        kernel: &GaussianKernel<D>,
        data: &[f32],
        shape: &[usize; D],
        index: &[f32],
        reduce: &mut R,
    ) {
        reduce.reset();
        for axis in 0..D {
            let c = f64::from(index[D - 1 - axis]);
            self.begin[axis] = kernel.axis_weights(axis, c, shape[axis], &mut self.weights[axis]);
            if self.weights[axis].is_empty() {
                return;
            }
        }
        let mut strides = [1usize; D];
        for axis in (0..D.saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        let mut pos = [0usize; D];
        loop {
            // ITK multiplies x's weight first, then y's, then z's.
            let mut weight = 1.0;
            let mut flat = 0;
            for axis in (0..D).rev() {
                weight *= self.weights[axis][pos[axis]];
                flat += (self.begin[axis] + pos[axis]) * strides[axis];
            }
            reduce.add(data[flat], weight);
            let mut axis = D;
            loop {
                if axis == 0 {
                    return;
                }
                axis -= 1;
                pos[axis] += 1;
                if pos[axis] < self.weights[axis].len() {
                    break;
                }
                pos[axis] = 0;
            }
        }
    }
}
