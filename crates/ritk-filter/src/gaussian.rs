use crate::edge::{GaussianSigma, InvalidSmoothingSigma};
use ritk_core::image::Image;
use ritk_image::tensor::Backend;
use ritk_image::tensor::Tensor;
use ritk_spatial::Spacing;

/// Default Gaussian kernel half-extent cap (`radius·2 + 1`), bounding the
/// per-axis convolution cost. Shared by [`GaussianFilter::new`] and the
/// native [`gaussian_smooth_flat_3d`] entry so both smooth identically.
pub const DEFAULT_MAX_KERNEL_WIDTH: usize = 32;

/// Gaussian smoothing filter.
///
/// Applies a Gaussian smoothing filter to an image using separable 1D convolutions.
/// This implementation respects the physical spacing of the image.
pub struct GaussianFilter<B = ()> {
    /// Per-axis sigma; `None` leaves that axis unsmoothed.
    sigmas: Vec<Option<GaussianSigma>>,
    max_kernel_width: usize,
    _b: std::marker::PhantomData<fn() -> B>,
}

impl<B> Clone for GaussianFilter<B> {
    fn clone(&self) -> Self {
        Self {
            sigmas: self.sigmas.clone(),
            max_kernel_width: self.max_kernel_width,
            _b: std::marker::PhantomData,
        }
    }
}

impl<B> GaussianFilter<B> {
    /// Create a new Gaussian filter with the given standard deviation (in physical units).
    ///
    /// # Arguments
    /// * `sigmas` - Standard deviation for each dimension in physical units (mm).
    pub fn new(sigmas: Vec<GaussianSigma>) -> Self {
        Self::from_axes(sigmas.into_iter().map(Some).collect())
    }

    /// Create a filter from an untrusted per-axis schedule in which `0` leaves
    /// that axis unsmoothed, as in pyramid levels and preprocessing steps.
    ///
    /// Every sigma is checked once by [`GaussianSigma::try_optional`], so a
    /// `NaN`, infinite or negative sigma is an error instead of a silent
    /// identity (#1618).
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSmoothingSigma`] for the first sigma that is negative
    /// or not finite.
    pub fn try_from_schedule(sigmas: &[f64]) -> Result<Self, InvalidSmoothingSigma> {
        sigmas
            .iter()
            .map(|&sigma| GaussianSigma::try_optional(sigma))
            .collect::<Result<_, _>>()
            .map(Self::from_axes)
    }

    fn from_axes(sigmas: Vec<Option<GaussianSigma>>) -> Self {
        Self {
            sigmas,
            max_kernel_width: DEFAULT_MAX_KERNEL_WIDTH,
            _b: std::marker::PhantomData,
        }
    }

    /// Whether no axis is smoothed (every scheduled sigma was `0`).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.sigmas.iter().all(Option::is_none)
    }

    /// Physical sigma of `axis` (`0.0` when unsmoothed); axes past the end of
    /// the schedule reuse the first sigma.
    fn axis_sigma(&self, axis: usize) -> f64 {
        self.sigmas
            .get(axis)
            .or_else(|| self.sigmas.first())
            .copied()
            .flatten()
            .map_or(0.0, GaussianSigma::get)
    }

    /// Set the maximum kernel width (radius * 2 + 1).
    pub fn with_max_kernel_width(mut self, width: usize) -> Self {
        self.max_kernel_width = width;
        self
    }

    /// Coeus-native sister of the legacy [`apply`](Self::apply) for 3-D images.
    ///
    /// Runs the identical separable zero-padded Gaussian smoothing as the Coeus
    /// [`apply`](Self::apply) path — the same per-axis `axis_kernel` builder
    /// (shared SSOT for the kernel) and the same zero (constant-0) boundary
    /// convolution that Coeus's `conv1d(padding = k/2)` performs — via the pure
    /// host core `convolve_zero_pad_3d`. No Coeus tensor is constructed;
    /// spatial metadata is preserved.
    ///
    /// The result matches the Coeus path to a derived floating-point tolerance
    /// (not bitwise): both evaluate the same separable zero-pad convolution with
    /// the same kernels, but Coeus's `conv1d` and this host core sum the taps in
    /// different orders, so results differ only by accumulation rounding
    /// (`O(width · ε · —–I—–∞)` per axis; see the differential tests).
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<C>(
        &self,
        image: &ritk_image::Image<f32, C, 3>,
        backend: &C,
    ) -> anyhow::Result<ritk_image::Image<f32, C, 3>>
    where
        C: coeus_core::ComputeBackend,
        C::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let spacing = [image.spacing()[0], image.spacing()[1], image.spacing()[2]];
        let sigmas: [f64; 3] = std::array::from_fn(|d| self.axis_sigma(d));
        let max_w = self.max_kernel_width;
        crate::native_support::map_flat_image(image, backend, move |vals, dims| {
            gaussian_smooth_native_flat(vals, dims, sigmas, spacing, max_w)
        })
    }
}

impl<B: Backend> GaussianFilter<B> {
    /// Apply the filter to an image.
    pub fn apply<const D: usize>(&self, image: &Image<f32, B, D>) -> Image<f32, B, D> {
        let (tensor, _, spacing, _, _) = image.clone().into_parts();
        let data = self.apply_tensor(tensor, &spacing);
        // Intensity-only filter: the acquisition geometry is unchanged, so the
        // coordinate map carries through.
        Image::new_like(data, image)
            .expect("filter preserves the statically validated image rank and map")
    }

    /// Apply the filter to a tensor directly.
    ///
    /// # Arguments
    /// * `input` - Input tensor
    /// * `spacing` - Physical spacing of the data (used to determine kernel size)
    pub fn apply_tensor<const D: usize>(
        &self,
        input: Tensor<f32, B>,
        spacing: &Spacing<D>,
    ) -> Tensor<f32, B> {
        let dims: [usize; D] = input
            .shape()
            .try_into()
            .expect("GaussianFilter preserves the const-generic image rank");
        let kernels = std::array::from_fn(|axis| {
            let sigma = self.axis_sigma(axis);
            (sigma > 1e-6 && dims[axis] > 1)
                .then(|| axis_kernel(sigma, spacing[axis], self.max_kernel_width))
        });
        let values = convolve_zero_pad_nd(
            input
                .to_vec()
                .expect("filter requires host-accessible tensors"),
            dims,
            &kernels,
        );
        Tensor::<f32, B>::from_slice(dims, &values)
            .expect("filter requires host-accessible tensors")
    }
}

fn convolve_zero_pad_nd<const D: usize>(
    mut values: Vec<f32>,
    shape: [usize; D],
    kernels: &[Option<Vec<f32>>; D],
) -> Vec<f32> {
    let mut output = vec![0.0; values.len()];
    let mut strides = [1usize; D];
    for axis in (0..D.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }

    for (axis, kernel) in kernels.iter().enumerate() {
        let Some(kernel) = kernel else {
            continue;
        };
        let radius = (kernel.len() / 2) as isize;
        let axis_len = shape[axis] as isize;
        let stride = strides[axis] as isize;
        for (index, value) in output.iter_mut().enumerate() {
            let position = ((index / strides[axis]) % shape[axis]) as isize;
            let line_start = index as isize - position * stride;
            *value = kernel
                .iter()
                .enumerate()
                .filter_map(|(tap, &weight)| {
                    let source_position = position + tap as isize - radius;
                    (0..axis_len)
                        .contains(&source_position)
                        .then(|| values[(line_start + source_position * stride) as usize] * weight)
                })
                .sum();
        }
        std::mem::swap(&mut values, &mut output);
    }
    values
}

/// Build the 1-D Gaussian smoothing kernel for one axis.
///
/// Shared SSOT for the per-axis kernel used by both the Coeus
/// [`GaussianFilter::apply`] path and the Coeus-native
/// [`GaussianFilter::apply_native`] path, so both convolve with identical
/// coefficients. The pixel-space sigma is `sigma_phys / spacing`; the kernel
/// half-width is `⌈3·pixel_sigma⌉` capped at `max_kernel_width` and forced odd,
/// then the coefficients are the normalised sampled Gaussian
/// ([`crate::gaussian_kernel`]).
fn axis_kernel(sigma_phys: f64, spacing: f64, max_kernel_width: usize) -> Vec<f32> {
    let pixel_sigma = sigma_phys / spacing;
    let radius = (3.0 * pixel_sigma).ceil() as usize;
    let mut width = (2 * radius + 1).min(max_kernel_width);
    if width.is_multiple_of(2) {
        width -= 1;
    }
    let actual_radius = (width - 1) / 2;
    crate::gaussian_kernel(pixel_sigma as f32, Some(actual_radius))
}

/// Native host core for [`GaussianFilter::apply_native`]: separable
/// zero-padded Gaussian smoothing on a flat z-major buffer, matching the Coeus
/// `conv1d(padding = k/2)` contract (per-axis `axis_kernel` +
/// `convolve_zero_pad_3d`). Shared by the native Gaussian path and the native
/// [`CannyEdgeDetector`](crate::edge::CannyEdgeDetector) smoothing stage, so no
/// backend is needed to smooth.
///
/// The result matches the Coeus path to a derived floating-point tolerance (not
/// bitwise): both evaluate the same kernels but sum the taps in different orders
/// (`conv1d` vs this correlation), differing only by accumulation rounding
/// (`O(width · ε · —–I—–∞)` per axis).
/// Separable Gaussian smoothing of a flat z-major 3-D volume — the
/// public entry to the [`GaussianFilter::apply_native`] host core for callers
/// operating directly on flat host buffers (no backend, no native `Image`
/// construction). Physical `sigmas`/`spacing` per axis; uses the shared
/// [`DEFAULT_MAX_KERNEL_WIDTH`], so the result matches [`GaussianFilter::apply`]
/// to the same derived accumulation-rounding tolerance as `apply_native`.
#[must_use]
pub fn gaussian_smooth_flat_3d(
    vals: &[f32],
    dims: [usize; 3],
    sigmas: [GaussianSigma; 3],
    spacing: [f64; 3],
) -> Vec<f32> {
    let sig = [sigmas[0].get(), sigmas[1].get(), sigmas[2].get()];
    gaussian_smooth_native_flat(vals, dims, sig, spacing, DEFAULT_MAX_KERNEL_WIDTH)
}

pub(crate) fn gaussian_smooth_native_flat(
    vals: &[f32],
    dims: [usize; 3],
    sigmas: [f64; 3],
    spacing: [f64; 3],
    max_kernel_width: usize,
) -> Vec<f32> {
    let mut data = vals.to_vec();
    for d in 0..3 {
        if sigmas[d] <= 1e-6 || dims[d] <= 1 {
            continue;
        }
        let kernel = axis_kernel(sigmas[d], spacing[d], max_kernel_width);
        data = convolve_zero_pad_3d(&data, dims, d, &kernel);
    }
    data
}

/// Separable sampled-Gaussian smoothing of a flat z-major volume with
/// **replicate** (ZeroFluxNeumann) boundaries.
///
/// Same per-axis kernels as [`gaussian_smooth_native_flat`] (so interior voxels
/// are identical), but out-of-range taps read the nearest edge voxel instead
/// of `0`, so a constant field is preserved exactly up to the border. Used by
/// [`CannyEdgeDetector`](crate::edge::CannyEdgeDetector), whose ITK
/// counterpart smooths with a ZeroFluxNeumann boundary; zero padding would
/// create an artificial intensity ramp (and hence spurious edges) on every
/// face of a bright volume.
pub(crate) fn gaussian_smooth_replicate_flat(
    vals: &[f32],
    dims: [usize; 3],
    sigmas: [f64; 3],
    spacing: [f64; 3],
    max_kernel_width: usize,
) -> Vec<f32> {
    let mut data = vals.to_vec();
    for d in 0..3 {
        if sigmas[d] <= 1e-6 || dims[d] <= 1 {
            continue;
        }
        let kernel = axis_kernel(sigmas[d], spacing[d], max_kernel_width);
        data = convolve_axis_3d(&data, dims, d, &kernel, AxisBoundary::Replicate);
    }
    data
}

/// Separable sampled-Gaussian **normalised convolution** of a flat z-major
/// volume: each output is the Gaussian-weighted mean of the in-bounds voxels
/// only, `(K∗I)/(K∗𝟙_Ω)` (Knutsson & Westin 1993, "Normalized and
/// differential convolution", CVPR).
///
/// Same per-axis kernels as [`gaussian_smooth_flat_3d`], so interior voxels
/// (kernel fully inside) match it up to the kernel's `Σw = 1` rounding; at the
/// border the zero-padded sum is
/// divided by the kernel mass that lies inside the image instead of being
/// darkened by the missing taps. The indicator `K∗𝟙_Ω` of a box domain is the
/// product of per-axis in-bounds masses, so dividing each axis pass by its own
/// mass is exact and needs no extra volume pass or buffer. A constant field is
/// preserved everywhere.
///
/// This is the local-moment estimator of neighbourhood cross-correlation:
/// ITK's `ANTSNeighborhoodCorrelationImageToImageMetricv4` and ANTs' `CC`
/// metric average only the neighbours inside the image, so their local
/// means/variances at the border are proper weighted moments (ritk#1467).
#[must_use]
pub fn gaussian_smooth_normalized_flat_3d(
    vals: &[f32],
    dims: [usize; 3],
    sigmas: [GaussianSigma; 3],
    spacing: [f64; 3],
) -> Vec<f32> {
    let mut data = vals.to_vec();
    for d in 0..3 {
        let sigma = sigmas[d].get();
        if sigma <= 1e-6 || dims[d] <= 1 {
            continue;
        }
        let kernel = axis_kernel(sigma, spacing[d], DEFAULT_MAX_KERNEL_WIDTH);
        data = convolve_axis_3d(&data, dims, d, &kernel, AxisBoundary::Normalized);
    }
    data
}

/// Out-of-range tap handling for [`convolve_axis_3d`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum AxisBoundary {
    /// Out-of-range taps contribute `0` (Coeus `conv1d` zero padding).
    Zero,
    /// Out-of-range taps read the nearest in-range voxel (ZeroFluxNeumann).
    Replicate,
    /// Out-of-range taps are dropped and the sum is divided by the in-range
    /// kernel mass (normalised convolution).
    Normalized,
}

/// Convolve a flat C-order `[nz, ny, nx]` volume along `dim` with `kernel`,
/// using zero (constant-0) boundary padding.
///
/// This reproduces Coeus `conv1d` with `padding = kernel.len() / 2`: for output
/// position `p`, `out[p] = Σ_k in[p − r + k] · kernel[k]` with `r = k/2` and any
/// out-of-range tap treated as `0`. The kernel is applied as correlation;
/// Gaussian kernels are symmetric, so this equals convolution. Zero padding
/// darkens boundary voxels (a constant field is *not* preserved at the edge),
/// matching the Coeus Gaussian filter exactly in contract.
pub(crate) fn convolve_zero_pad_3d(
    data: &[f32],
    dims: [usize; 3],
    dim: usize,
    kernel: &[f32],
) -> Vec<f32> {
    convolve_axis_3d(data, dims, dim, kernel, AxisBoundary::Zero)
}

/// Correlate a flat C-order `[nz, ny, nx]` volume along `dim` with `kernel`
/// (`out[p] = Σ_k in[p − r + k] · kernel[k]`, `r = len/2`) under `boundary`.
fn convolve_axis_3d(
    data: &[f32],
    dims: [usize; 3],
    dim: usize,
    kernel: &[f32],
    boundary: AxisBoundary,
) -> Vec<f32> {
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    let r = (kernel.len() / 2) as isize;
    let (stride, len) = match dim {
        0 => (ny * nx, nz),
        1 => (nx, ny),
        2 => (1, nx),
        _ => unreachable!("3-D volume has axes 0..=2"),
    };
    let stride_i = stride as isize;
    let len_i = len as isize;
    moirai::map_collect_index_with::<moirai::Adaptive, _, _>(n, |idx| {
        // Position of this voxel along `dim`, and the flat offset of its line start.
        let p = match dim {
            0 => idx / (ny * nx),
            1 => (idx % (ny * nx)) / nx,
            _ => idx % nx,
        } as isize;
        let base = idx as isize - p * stride_i;
        let mut acc = 0.0f32;
        let mut mass = 0.0f32;
        for (k, &w) in kernel.iter().enumerate() {
            let sp = p + k as isize - r;
            if sp >= 0 && sp < len_i {
                acc += data[(base + sp * stride_i) as usize] * w;
                mass += w;
            } else if boundary == AxisBoundary::Replicate {
                let sp = sp.clamp(0, len_i - 1);
                acc += data[(base + sp * stride_i) as usize] * w;
            }
        }
        if boundary == AxisBoundary::Normalized {
            // The centre tap is always in range, so `mass > 0`.
            acc / mass
        } else {
            acc
        }
    })
}
