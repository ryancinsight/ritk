use anyhow::{bail, Result};
use iris::color::{map::Grayscale, ColorMap, Normalized};

/// Linear-LUT colormaps (delegated to `iris::color::ColorMap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colormap {
    /// Greyscale — delegated to `iris::color::map::Grayscale`. ITK default.
    Grey,
    /// Red ramp — `(s, 0, 0)`.
    Red,
    /// Green ramp — `(0, s, 0)`.
    Green,
    /// Blue ramp — `(0, 0, s)`.
    Blue,
}

impl Colormap {
    /// Parse a case-insensitive colormap name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "grey" | "gray" => Ok(Self::Grey),
            "red" => Ok(Self::Red),
            "green" => Ok(Self::Green),
            "blue" => Ok(Self::Blue),
            other => bail!(
                "ScalarToRGBColormap: colormap '{other}' is not a linear LUT; \
                 only grey/red/green/blue are supported"
            ),
        }
    }

    #[inline]
    fn sample_rgb(self, norm: Normalized) -> [f32; 3] {
        // All four maps share the same intensity transfer. Select the
        // visible channels after ITK truncation, without rounding to RGBA8.
        let intensity = (Grayscale.sample(norm).channels()[0] * 255.0).floor();
        match self {
            Self::Grey => [intensity; 3],
            Self::Red => [intensity, 0.0, 0.0],
            Self::Green => [0.0, intensity, 0.0],
            Self::Blue => [0.0, 0.0, intensity],
        }
    }
}

/// Scalar-to-RGB colormap filter.
#[derive(Debug, Clone, Copy)]
pub struct ScalarToRGBColormapFilter {
    colormap: Colormap,
}

impl ScalarToRGBColormapFilter {
    /// Construct with the given colormap.
    pub fn new(colormap: Colormap) -> Self {
        Self { colormap }
    }

    /// Apply the colormap, returning a 3-component RGB image (channel values in
    /// `[0, 255]`). Finite pixels set the extrema. Nonfinite pixels and
    /// volumes without two distinct finite values display as black.
    pub fn apply<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::ColorVolume<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, _) = ritk_tensor_ops::native::extract_image_vec(image)?;
        let (min, max) = vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        // If max - min overflows, halve all three operands before
        // subtraction. Both differences then fit in [-MAX, MAX]. The
        // common factor cancels in the quotient. Use the original scale
        // for finite spans, including adjacent subnormal endpoints.
        let scale = if (max - min).is_infinite() { 0.5 } else { 1.0 };
        let low = min * scale;
        let span = max * scale - low;
        let mut interleaved = Vec::with_capacity(vals.len() * 3);
        for &value in &vals {
            let t = if span > 0.0 && value.is_finite() {
                (value * scale - low) / span
            } else {
                0.0
            };
            // Monotonicity keeps each finite numerator in [0, span].
            let norm = Normalized::new(t)?;
            interleaved.extend_from_slice(&self.colormap.sample_rgb(norm));
        }

        ritk_image::ColorVolume::<f32, B, 3>::from_flat_like_on(interleaved, image, backend)
    }
}
