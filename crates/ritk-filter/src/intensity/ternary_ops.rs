//! Pixelwise three-image arithmetic filters.
//!
//! Each filter combines three co-registered images of identical shape via a
//! pointwise ternary operation applied independently to every voxel.
//!
//! - `TernaryAddImageFilter`: `out(x) = a(x) + b(x) + c(x)`
//! - `TernaryMagnitudeImageFilter`: `out(x) = √(a² + b² + c²)`
//! - `TernaryMagnitudeSquaredImageFilter`: `out(x) = a² + b² + c²`
//!
//! Spatial metadata is taken from the first input. A shape mismatch returns
//! `Err`. One generic [`TernaryOpFilter<Op>`] over a [`TernaryOp`] ZST covers
//! every variant (cf. [`super::binary_ops::BinaryOpFilter`]).
//!
//! # ITK / SimpleITK Parity
//! `TernaryAddImageFilter`, `TernaryMagnitudeImageFilter`,
//! `TernaryMagnitudeSquaredImageFilter` (`sitk.TernaryAdd`,
//! `sitk.TernaryMagnitude`, `sitk.TernaryMagnitudeSquared`).

use coeus_core::ComputeBackend;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec as extract, rebuild};

/// Pointwise ternary operation on a voxel triple (zero-sized strategy type).
pub trait TernaryOp: Default {
    /// Apply the operation to one voxel triple.
    fn apply(a: f32, b: f32, c: f32) -> f32;
}

/// Sum: `a + b + c`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TernaryAddOp;

/// Magnitude: `√(a² + b² + c²)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TernaryMagnitudeOp;

/// Squared magnitude: `a² + b² + c²`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TernaryMagnitudeSquaredOp;

impl TernaryOp for TernaryAddOp {
    #[inline]
    fn apply(a: f32, b: f32, c: f32) -> f32 {
        a + b + c
    }
}

impl TernaryOp for TernaryMagnitudeOp {
    #[inline]
    fn apply(a: f32, b: f32, c: f32) -> f32 {
        TernaryMagnitudeSquaredOp::apply(a, b, c).sqrt()
    }
}

impl TernaryOp for TernaryMagnitudeSquaredOp {
    #[inline]
    fn apply(a: f32, b: f32, c: f32) -> f32 {
        // ITK's expression contracts the first and last additions on Apple
        // ARM64. Each fused operation rounds once in the input precision.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            c.mul_add(c, a.mul_add(a, b * b))
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            a * a + b * b + c * c
        }
    }
}

/// Generic pixelwise three-image filter parameterised by a [`TernaryOp`] ZST.
#[derive(Debug, Clone, Default)]
pub struct TernaryOpFilter<Op: TernaryOp> {
    _op: core::marker::PhantomData<Op>,
}

impl<Op: TernaryOp> TernaryOpFilter<Op> {
    /// Create a new filter.
    pub fn new() -> Self {
        Self {
            _op: core::marker::PhantomData,
        }
    }

    /// Apply the ternary operation to three co-registered images.
    pub fn apply<B: Backend>(
        &self,
        a: &Image<f32, B, 3>,
        b: &Image<f32, B, 3>,
        c: &Image<f32, B, 3>,
    ) -> anyhow::Result<Image<f32, B, 3>> {
        let (sa, sb, sc) = (a.shape(), b.shape(), c.shape());
        anyhow::ensure!(
            sa == sb && sb == sc,
            "ternary image filter: shape mismatch {:?} / {:?} / {:?}",
            sa,
            sb,
            sc
        );
        let (av, dims) = extract(a)?;
        let (bv, _) = extract(b)?;
        let (cv, _) = extract(c)?;
        let out: Vec<f32> = av
            .iter()
            .zip(bv.iter())
            .zip(cv.iter())
            .map(|((&x, &y), &z)| Op::apply(x, y, z))
            .collect();
        Ok(rebuild(out, dims, a))
    }

    /// Apply the ternary operation to three co-registered Coeus-native images.
    pub fn apply_native<B>(
        &self,
        a: &Image<f32, B, 3>,
        b: &Image<f32, B, 3>,
        c: &Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<Image<f32, B, 3>>
    where
        B: ComputeBackend,
    {
        let (sa, sb, sc) = (a.shape(), b.shape(), c.shape());
        anyhow::ensure!(
            sa == sb && sb == sc,
            "ternary image filter: shape mismatch {sa:?} / {sb:?} / {sc:?}"
        );
        let av = a.data_cow_on(backend)?.into_owned();
        let bv = b.data_cow_on(backend)?.into_owned();
        let cv = c.data_cow_on(backend)?.into_owned();
        let values = av
            .iter()
            .zip(&bv)
            .zip(&cv)
            .map(|((&x, &y), &z)| Op::apply(x, y, z))
            .collect();
        Image::from_flat_on(
            values,
            sa,
            *a.origin(),
            *a.spacing(),
            *a.direction(),
            backend,
        )
        .map(|out| out.with_coordinate_map_of(a))
    }
}

/// Pixelwise sum of three images. ITK Parity: `TernaryAddImageFilter`.
pub type TernaryAddImageFilter = TernaryOpFilter<TernaryAddOp>;
/// Pixelwise magnitude of three images. ITK Parity: `TernaryMagnitudeImageFilter`.
pub type TernaryMagnitudeImageFilter = TernaryOpFilter<TernaryMagnitudeOp>;
/// Pixelwise squared magnitude of three images. ITK Parity: `TernaryMagnitudeSquaredImageFilter`.
pub type TernaryMagnitudeSquaredImageFilter = TernaryOpFilter<TernaryMagnitudeSquaredOp>;
