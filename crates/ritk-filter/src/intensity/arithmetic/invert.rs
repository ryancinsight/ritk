use ritk_core::image::Image;
use ritk_image::tensor::Backend;
use ritk_tensor_ops::{extract_vec_infallible as extract_vec, rebuild};

use crate::native_support::map_flat_image;

/// Intensity inversion filter.
///
/// # Mathematical Specification
///
/// `out(x) = maximum - in(x)`
///
/// where `maximum` is either user-specified ([`with_maximum`](Self::with_maximum))
/// or, by default ([`new`](Self::new)), derived from the image:
///   `maximum = max_{x} in(x)`.
///
/// With the automatic maximum the input's maximum voxel maps to `0.0` and the
/// input's minimum voxel maps to `max(in) - min(in)`.
///
/// # Default maximum vs ITK / SimpleITK
///
/// The automatic image maximum is a ritk choice, **not** the ITK default:
///
/// | Toolkit | default `maximum` |
/// |---|---|
/// | ITK `InvertIntensityImageFilter` | `NumericTraits<InputPixelType>::max()` (`FLT_MAX` for `f32`) |
/// | SimpleITK `InvertIntensity` | `255` |
/// | ritk `InvertIntensityFilter::new()` | `max(in)` |
///
/// For an `f32` volume the ITK default yields values near `3.4e38`, and the
/// SimpleITK default assumes an 8-bit range, so neither is a useful
/// data-independent default for floating-point medical images. The image
/// maximum keeps the output in `[0, max − min]` at the cost of one read-only
/// reduction pass. To reproduce a ported ITK/SimpleITK pipeline exactly, pass
/// its maximum explicitly, e.g. `with_maximum(255.0)` for SimpleITK's default
/// (the ritk Python binding `invert_intensity` defaults to `255`).
///
/// # Properties
/// - `InvertIntensity(InvertIntensity(I, M), M) = I` (involution when M is fixed).
/// - Constant image with value `c` maps to all-zero output (using auto maximum).
/// - With the automatic maximum the filter is not an involution, because the
///   maximum of the inverted image is `max − min`, not `max`.
///
/// # References
/// - ITK `itk::InvertIntensityImageFilter<TImage>`.
/// - `SimpleITK::InvertIntensity(image, maximum)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct InvertIntensityFilter {
    /// Fixed inversion maximum.  When `None`, the image maximum is used.
    maximum: Option<f32>,
}

impl InvertIntensityFilter {
    /// Construct with automatic maximum `max(in)` derived from the input image
    /// (not the ITK/SimpleITK default; see the type-level docs).
    pub fn new() -> Self {
        Self { maximum: None }
    }

    /// Construct with a fixed maximum value.
    ///
    /// `maximum` must be finite; the result is undefined if `maximum` is NaN or
    /// infinite (no error is raised; values saturate silently).
    pub fn with_maximum(maximum: f32) -> Self {
        Self {
            maximum: Some(maximum),
        }
    }

    /// Apply intensity inversion to a 3-D image.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Image<f32, B, 3> {
        let (vals, dims) = extract_vec(image);
        let max_val = self
            .maximum
            .unwrap_or_else(|| vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
        let out: Vec<f32> = vals.into_iter().map(|v| max_val - v).collect();
        rebuild(out, dims, image)
    }

    /// Apply intensity inversion to a Coeus-native 3-D image.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        map_flat_image(image, backend, |values, _| {
            let maximum = self
                .maximum
                .unwrap_or_else(|| values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            values.iter().map(|&value| maximum - value).collect()
        })
    }
}

#[cfg(test)]
#[path = "tests_invert.rs"]
mod tests;
