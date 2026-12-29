use anyhow::{bail, Result};
use iris::color::{map::Grayscale, ColorMap, Normalized, Rgba};

#[derive(Clone, Copy)]
struct RedRamp;

impl ColorMap for RedRamp {
    fn sample(self, value: Normalized) -> Rgba {
        Rgba::new([value.get(), 0.0, 0.0, 1.0])
            .unwrap_or_else(|_| Grayscale.sample(Normalized::from_u8(0)))
    }
}

#[derive(Clone, Copy)]
struct GreenRamp;

impl ColorMap for GreenRamp {
    fn sample(self, value: Normalized) -> Rgba {
        Rgba::new([0.0, value.get(), 0.0, 1.0])
            .unwrap_or_else(|_| Grayscale.sample(Normalized::from_u8(0)))
    }
}

#[derive(Clone, Copy)]
struct BlueRamp;

impl ColorMap for BlueRamp {
    fn sample(self, value: Normalized) -> Rgba {
        Rgba::new([0.0, 0.0, value.get(), 1.0])
            .unwrap_or_else(|_| Grayscale.sample(Normalized::from_u8(0)))
    }
}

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
        let rgba = match self {
            Self::Grey => Grayscale.sample(norm),
            Self::Red => RedRamp.sample(norm),
            Self::Green => GreenRamp.sample(norm),
            Self::Blue => BlueRamp.sample(norm),
        };
        let &[r, g, b, _] = rgba.channels();
        [
            (r * 255.0).floor(),
            (g * 255.0).floor(),
            (b * 255.0).floor(),
        ]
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
    /// `[0, 255]`).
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
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let range = max - min;

        let n = vals.len();
        let mut interleaved = vec![0.0f32; n * 3];
        for (i, &v) in vals.iter().enumerate() {
            let t = if range > 0.0 && v.is_finite() {
                ((v - min) / range).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let norm = Normalized::new(t).unwrap_or_else(|_| Normalized::from_u8(0));
            let [cr, cg, cb] = self.colormap.sample_rgb(norm);
            interleaved[3 * i] = cr;
            interleaved[3 * i + 1] = cg;
            interleaved[3 * i + 2] = cb;
        }

        ritk_image::ColorVolume::<f32, B, 3>::from_flat_like_on(interleaved, image, backend)
    }
}
