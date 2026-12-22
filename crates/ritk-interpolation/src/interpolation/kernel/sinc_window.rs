//! Window functions for windowed-sinc interpolation.
//!
//! Each window is a zero-sized marker type implementing [`SincWindow`]; the
//! interpolator is generic over the window, so every window shares one kernel
//! ([`windowed_sinc_kernel`]) and one tap loop, monomorphised per window.
//!
//! The five windows and their formulas are ITK's, from
//! `Modules/Core/ImageFunction/include/itkWindowedSincInterpolateImageFunction.h`
//! (`itk::Function::{Cosine,Hamming,Welch,Lanczos,Blackman}WindowFunction`),
//! where `m` is the kernel radius:
//!
//! ```text
//! Cosine    w(x) = cos(π x / (2 m))
//! Hamming   w(x) = 0.54 + 0.46 cos(π x / m)
//! Welch     w(x) = 1 − x² / m²
//! Lanczos   w(x) = sinc(x / m) = sin(π x / m) / (π x / m),  w(0) = 1
//! Blackman  w(x) = 0.42 + 0.5 cos(π x / m) + 0.08 cos(2 π x / m)
//! ```
//!
//! The windowed-sinc kernel is `K(x) = w(x) · sinc(x)` for `|x| < m` and `0`
//! otherwise, with `sinc(x) = sin(π x) / (π x)` and `sinc(0) = 1` (ITK's
//! `WindowedSincInterpolateImageFunction::Sinc`).

use std::f64::consts::PI;
use std::fmt::Debug;

/// A window function `w(x)` that tapers the sinc kernel to radius `m`.
///
/// Implemented by the zero-sized markers [`CosineWindow`], [`HammingWindow`],
/// [`WelchWindow`], [`LanczosWindow`] and [`BlackmanWindow`].
pub trait SincWindow: Copy + Default + Debug + Send + Sync + 'static {
    /// The window's value at offset `x` for a kernel of radius `m`
    /// (`|x| < m`).
    fn window(x: f64, m: f64) -> f64;
}

/// ITK `CosineWindowFunction`: `w(x) = cos(π x / (2 m))`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CosineWindow;

impl SincWindow for CosineWindow {
    #[inline]
    fn window(x: f64, m: f64) -> f64 {
        (x * (PI / (2.0 * m))).cos()
    }
}

/// ITK `HammingWindowFunction`: `w(x) = 0.54 + 0.46 cos(π x / m)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct HammingWindow;

impl SincWindow for HammingWindow {
    #[inline]
    fn window(x: f64, m: f64) -> f64 {
        0.54 + 0.46 * (x * (PI / m)).cos()
    }
}

/// ITK `WelchWindowFunction`: `w(x) = 1 − x² / m²`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WelchWindow;

impl SincWindow for WelchWindow {
    #[inline]
    fn window(x: f64, m: f64) -> f64 {
        1.0 - x * (1.0 / (m * m)) * x
    }
}

/// ITK `LanczosWindowFunction`: `w(x) = sinc(x / m)`, `w(0) = 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LanczosWindow;

impl SincWindow for LanczosWindow {
    #[inline]
    fn window(x: f64, m: f64) -> f64 {
        if x == 0.0 {
            return 1.0;
        }
        let z = (PI / m) * x;
        z.sin() / z
    }
}

/// ITK `BlackmanWindowFunction`:
/// `w(x) = 0.42 + 0.5 cos(π x / m) + 0.08 cos(2 π x / m)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BlackmanWindow;

impl SincWindow for BlackmanWindow {
    #[inline]
    fn window(x: f64, m: f64) -> f64 {
        0.42 + 0.5 * (x * (PI / m)).cos() + 0.08 * (x * (2.0 * PI / m)).cos()
    }
}

/// Windowed-sinc kernel `K(x) = w(x) · sinc(x)` of radius `A`, zero for
/// `|x| >= A`.
#[inline]
pub(crate) fn windowed_sinc_kernel<const A: usize, W: SincWindow>(x: f64) -> f64 {
    let m = A as f64;
    if x.abs() >= m {
        return 0.0;
    }
    let sinc = if x == 0.0 {
        1.0
    } else {
        let pi_x = PI * x;
        pi_x.sin() / pi_x
    };
    W::window(x, m) * sinc
}
