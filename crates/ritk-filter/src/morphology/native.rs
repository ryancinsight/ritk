//! Coeus-native binary-morphology operations.
//!
//! Each wrapper marshals a [`ritk_image::Image`] boundary around the
//! same substrate-agnostic core its Coeus counterpart calls, via
//! `crate::native_support::map_flat_image` — generic over
//! `B: ComputeBackend`, statically dispatched, zero-cost.

use anyhow::Result;
use coeus_core::ComputeBackend;
use ritk_image::Image;

use crate::native_support::map_flat_image;

use super::binary_closing::closing_safe_border;
use super::binary_dilate::dilate_binary_3d;
use super::binary_erode::erode_binary_3d;
use super::binary_fillhole::fill_holes_3d;
use super::types::Foreground;

/// Binary erosion on a Coeus-backed image.
///
/// See [`super::binary_erode::BinaryErodeFilter`] for the mathematical
/// specification, boundary handling, and ITK parity; this function computes
/// the identical contract via the identical core routine, only the image
/// boundary differs.
pub fn binary_erode<B>(
    image: &Image<f32, B, 3>,
    radius: usize,
    foreground: impl Into<Foreground>,
    backend: &B,
) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
{
    let foreground: Foreground = foreground.into();
    map_flat_image(image, backend, |vals, dims| {
        erode_binary_3d(vals, dims, radius, foreground)
    })
}

/// Binary dilation on a Coeus-backed image.
///
/// See [`super::binary_dilate::BinaryDilateFilter`] for the mathematical
/// specification, boundary handling, and ITK parity; this function computes
/// the identical contract via the identical core routine, only the image
/// boundary differs.
pub fn binary_dilate<B>(
    image: &Image<f32, B, 3>,
    radius: usize,
    foreground: impl Into<Foreground>,
    backend: &B,
) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
{
    let foreground: Foreground = foreground.into();
    map_flat_image(image, backend, |vals, dims| {
        dilate_binary_3d(vals, dims, radius, foreground)
    })
}

/// Binary morphological closing (`erode ∘ dilate`) on a Coeus-backed image.
///
/// See [`super::binary_closing::BinaryMorphologicalClosing`] for the
/// mathematical specification and ITK parity; this function computes the
/// identical contract via the identical core routines, only the image
/// boundary differs.
pub fn binary_closing<B>(
    image: &Image<f32, B, 3>,
    radius: usize,
    foreground: impl Into<Foreground>,
    backend: &B,
) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
{
    let foreground: Foreground = foreground.into();
    map_flat_image(image, backend, |vals, dims| {
        closing_safe_border(vals, dims, radius, foreground)
    })
}

/// Binary morphological opening (`dilate ∘ erode`) on a Coeus-backed image.
///
/// See [`super::binary_opening::BinaryMorphologicalOpening`] for the
/// mathematical specification and ITK parity; this function computes the
/// identical contract via the identical core routines, only the image
/// boundary differs.
pub fn binary_opening<B>(
    image: &Image<f32, B, 3>,
    radius: usize,
    foreground: impl Into<Foreground>,
    backend: &B,
) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
{
    let foreground: Foreground = foreground.into();
    map_flat_image(image, backend, |vals, dims| {
        let eroded = erode_binary_3d(vals, dims, radius, foreground);
        dilate_binary_3d(&eroded, dims, radius, foreground.output_predicate())
    })
}

/// Fill enclosed holes in a Coeus-backed binary image.
///
/// See [`super::binary_fillhole::BinaryFillholeFilter`] for the mathematical
/// specification and ITK parity. This boundary calls the same 6-connected
/// flood-fill core as the Coeus image implementation.
pub fn binary_fill_holes<B>(
    image: &Image<f32, B, 3>,
    foreground: impl Into<Foreground>,
    backend: &B,
) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
{
    let foreground: Foreground = foreground.into();
    map_flat_image(image, backend, |vals, dims| {
        fill_holes_3d(vals, dims, foreground)
    })
}

#[cfg(test)]
#[path = "tests_native.rs"]
mod tests;
