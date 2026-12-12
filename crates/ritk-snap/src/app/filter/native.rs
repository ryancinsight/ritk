//! Coeus-native Snap filter dispatch.
//!
//! The viewer owns host-side [`crate::LoadedVolume`] buffers, while native RITK
//! filters operate on `ritk_image::Image`. This module is the sole
//! explicit application boundary between those representations. Every current
//! [`FilterKind`] enters this native path; unsupported variants cannot silently
//! continue through a legacy provider.

use anyhow::{Context, Result};
use coeus_core::SequentialBackend;
use ritk_filter::{
    morphology::native::{
        binary_closing, binary_dilate, binary_erode, binary_fill_holes, binary_opening,
    },
    AbsImageFilter, AcosImageFilter, AsinImageFilter, AtanImageFilter, BedSeparationFilter,
    BinaryContourImageFilter, BoundedReciprocalImageFilter, ClaheFilter, ClampImageFilter,
    ConstantPadImageFilter, CosImageFilter, CprConfig, CprImageFilter, CurvatureFlowConfig,
    CurvatureFlowImageFilter, DistanceTransformImageFilter, ExpImageFilter, FlipImageFilter,
    GaussianFilter, GaussianSigma, GradientAnisotropicDiffusionFilter, GradientDiffusionConfig,
    GrayscaleClosingFilter, GrayscaleDilation, GrayscaleErosion, GrayscaleFillholeFilter,
    GrayscaleGeodesicDilationFilter, GrayscaleGeodesicErosionFilter,
    GrayscaleMorphologicalGradientFilter, GrayscaleOpeningFilter, HistogramEqualizationFilter,
    InvertIntensityFilter, LabelContourImageFilter, LogImageFilter, MeanImageFilter, MedianFilter,
    MirrorPadImageFilter, NormalizeImageFilter, PermuteAxesImageFilter,
    RegionOfInterestImageFilter, RescaleIntensityFilter, ShiftScaleImageFilter,
    SignedDistanceTransformImageFilter, SinImageFilter, SqrtImageFilter, SquareImageFilter,
    TanImageFilter, ThresholdImageFilter, TileMeanShrinkFilter, UnsharpMaskFilter,
    VotingBinaryImageFilter, WrapPadImageFilter, ZeroCrossingImageFilter,
};
use ritk_image::Image;
use ritk_segmentation::{
    labeling::Connectivity as SegmentationConnectivity, BinaryThreshold, ConfidenceConnectedFilter,
    ConnectedComponentsFilter, ConnectedThresholdFilter, MultiOtsuThreshold,
    NeighborhoodConnectedFilter, RelabelComponentFilter,
};
use ritk_spatial::{Direction, Point, Spacing};
use std::ops::Deref;

use crate::{FilterKind, LoadedVolume};

/// Host representation of a Coeus-native filter result.
///
/// The viewer owns the displayed geometry, so every native result carries the
/// image metadata required to replace it consistently with its pixel data.
#[derive(Debug)]
pub(super) struct NativeFilterOutput {
    pub(super) data: Vec<f32>,
    pub(super) shape: [usize; 3],
    pub(super) origin: [f64; 3],
    pub(super) spacing: [f64; 3],
    pub(super) direction: [f64; 9],
}

impl Deref for NativeFilterOutput {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl PartialEq<Vec<f32>> for NativeFilterOutput {
    fn eq(&self, other: &Vec<f32>) -> bool {
        self.data == *other
    }
}

impl NativeFilterOutput {
    #[inline]
    fn from_image(
        output: Image<f32, SequentialBackend, 3>,
        backend: &SequentialBackend,
    ) -> Result<Self> {
        Ok(Self {
            data: output.data_cow_on(backend)?.into_owned(),
            shape: output.shape(),
            origin: output.origin().to_array(),
            spacing: output.spacing().to_array(),
            direction: output.direction().to_row_major(),
        })
    }

    #[inline]
    fn from_cpr_image(
        output: Image<f32, SequentialBackend, 2>,
        backend: &SequentialBackend,
    ) -> Result<Self> {
        let [rows, columns] = output.shape();
        Ok(Self {
            data: output.data_cow_on(backend)?.into_owned(),
            shape: [1, rows, columns],
            origin: [0.0, output.origin()[0], output.origin()[1]],
            spacing: [1.0, output.spacing()[0], output.spacing()[1]],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        })
    }
}

/// Apply a filter through the Coeus-native image substrate.
///
/// Every current [`FilterKind`] has a native implementation. A provider or
/// input contract failure is returned to the caller without a legacy fallback.
pub(super) fn apply_if_supported(
    volume: &LoadedVolume,
    filter: &FilterKind,
) -> Option<Result<NativeFilterOutput>> {
    if let FilterKind::Cpr {
        control_points,
        num_path_samples,
        cross_section_half_width,
        num_cross_samples,
    } = filter
    {
        return Some(apply_cpr(
            volume,
            control_points,
            *num_path_samples as usize,
            f64::from(*cross_section_half_width),
            *num_cross_samples as usize,
        ));
    }

    Some(apply_supported_filter(volume, filter))
}

fn native_image_from_volume(
    volume: &LoadedVolume,
    backend: &SequentialBackend,
) -> Result<Image<f32, SequentialBackend, 3>> {
    if volume.channels != 1 {
        anyhow::bail!(
            "native scalar filters require a scalar volume, received {} interleaved channels",
            volume.channels
        );
    }

    Image::from_flat_on(
        (*volume.data).clone(),
        volume.shape,
        Point::new(volume.origin),
        Spacing::new(volume.spacing),
        Direction::from_rows([
            [
                volume.direction[0],
                volume.direction[1],
                volume.direction[2],
            ],
            [
                volume.direction[3],
                volume.direction[4],
                volume.direction[5],
            ],
            [
                volume.direction[6],
                volume.direction[7],
                volume.direction[8],
            ],
        ]),
        backend,
    )
    .context("cannot construct Coeus-native image from loaded volume")
}

fn apply_cpr(
    volume: &LoadedVolume,
    control_points: &[[f64; 3]],
    num_path_samples: usize,
    cross_section_half_width: f64,
    num_cross_samples: usize,
) -> Result<NativeFilterOutput> {
    let backend = SequentialBackend;
    let image = native_image_from_volume(volume, &backend)?;

    let output = CprImageFilter::new(
        control_points.to_vec(),
        CprConfig {
            num_path_samples,
            cross_section_half_width,
            num_cross_samples,
        },
    )
    .apply_native(&image, &backend)
    .context("Coeus-native CPR failed")?;

    NativeFilterOutput::from_cpr_image(output, &backend)
}

fn apply_supported_filter(
    volume: &LoadedVolume,
    filter: &FilterKind,
) -> Result<NativeFilterOutput> {
    let backend = SequentialBackend;
    let image = native_image_from_volume(volume, &backend)?;

    let output = match filter {
        FilterKind::Gaussian { sigma } => {
            GaussianFilter::<()>::new(vec![GaussianSigma::new_unchecked(f64::from(*sigma)); 3])
                .apply_native(&image, &backend)
        }
        FilterKind::BedSeparation(config) => {
            BedSeparationFilter::new(*config).apply_native(&image, &backend)
        }
        FilterKind::Abs => AbsImageFilter::new().apply_native(&image, &backend),
        FilterKind::Square => SquareImageFilter::new().apply_native(&image, &backend),
        FilterKind::Sqrt => SqrtImageFilter::new().apply_native(&image, &backend),
        FilterKind::Log => LogImageFilter::new().apply_native(&image, &backend),
        FilterKind::Exp => ExpImageFilter::new().apply_native(&image, &backend),
        FilterKind::InvertIntensity { maximum } => match maximum {
            Some(maximum) => {
                InvertIntensityFilter::with_maximum(*maximum).apply_native(&image, &backend)
            }
            None => InvertIntensityFilter::new().apply_native(&image, &backend),
        },
        FilterKind::Clamp { lower, upper } => {
            ClampImageFilter::new(*lower, *upper).apply_native(&image, &backend)
        }
        FilterKind::ShiftScale { shift, scale } => {
            ShiftScaleImageFilter::new(*shift, *scale).apply_native(&image, &backend)
        }
        FilterKind::RescaleIntensity { out_min, out_max } => {
            RescaleIntensityFilter::new(*out_min, *out_max).apply_native(&image, &backend)
        }
        FilterKind::NormalizeIntensity => {
            NormalizeImageFilter::new().apply_native(&image, &backend)
        }
        FilterKind::FlipZ => FlipImageFilter::flip_z().apply_native(&image, &backend),
        FilterKind::FlipY => FlipImageFilter::flip_y().apply_native(&image, &backend),
        FilterKind::FlipX => FlipImageFilter::flip_x().apply_native(&image, &backend),
        FilterKind::RegionOfInterest {
            start_z,
            start_y,
            start_x,
            size_z,
            size_y,
            size_x,
        } => RegionOfInterestImageFilter::new(
            [*start_z, *start_y, *start_x],
            [*size_z, *size_y, *size_x],
        )
        .apply_native(&image, &backend),
        FilterKind::PermuteAxes {
            order_0,
            order_1,
            order_2,
        } => PermuteAxesImageFilter::new([*order_0, *order_1, *order_2])
            .apply_native(&image, &backend),
        FilterKind::Shrink {
            factor_z,
            factor_y,
            factor_x,
        } => TileMeanShrinkFilter::new([*factor_z, *factor_y, *factor_x])
            .apply_native(&image, &backend),
        FilterKind::ConstantPad {
            pad_lower_z,
            pad_lower_y,
            pad_lower_x,
            pad_upper_z,
            pad_upper_y,
            pad_upper_x,
            constant,
        } => ConstantPadImageFilter::new(
            ritk_filter::Padding::new([*pad_lower_z, *pad_lower_y, *pad_lower_x]),
            ritk_filter::Padding::new([*pad_upper_z, *pad_upper_y, *pad_upper_x]),
            *constant,
        )
        .apply_native(&image, &backend),
        FilterKind::MirrorPad {
            pad_lower_z,
            pad_lower_y,
            pad_lower_x,
            pad_upper_z,
            pad_upper_y,
            pad_upper_x,
        } => MirrorPadImageFilter::new(
            ritk_filter::Padding::new([*pad_lower_z, *pad_lower_y, *pad_lower_x]),
            ritk_filter::Padding::new([*pad_upper_z, *pad_upper_y, *pad_upper_x]),
        )
        .apply_native(&image, &backend),
        FilterKind::WrapPad {
            pad_lower_z,
            pad_lower_y,
            pad_lower_x,
            pad_upper_z,
            pad_upper_y,
            pad_upper_x,
        } => WrapPadImageFilter::new(
            ritk_filter::Padding::new([*pad_lower_z, *pad_lower_y, *pad_lower_x]),
            ritk_filter::Padding::new([*pad_upper_z, *pad_upper_y, *pad_upper_x]),
        )
        .apply_native(&image, &backend),
        FilterKind::MaskThreshold { threshold } => {
            // Passthrough mask: keep values strictly greater than threshold, zero out the rest.
            // Uses ThresholdMode::Outside([t + ulp, MAX]) so values AT or BELOW threshold are zeroed
            // while values strictly above threshold pass through unchanged.
            // Passthrough mask: keep values strictly greater than threshold, zero out the rest.
            let t = f32::from(*threshold);
            let lower = t + f32::EPSILON * t.abs().max(1.0);
            ThresholdImageFilter::outside(lower, f32::MAX, 0.0).apply_native(&image, &backend)
        }
        FilterKind::Atan => AtanImageFilter::new().apply_native(&image, &backend),
        FilterKind::Sin => SinImageFilter::new().apply_native(&image, &backend),
        FilterKind::Cos => CosImageFilter::new().apply_native(&image, &backend),
        FilterKind::Tan => TanImageFilter::new().apply_native(&image, &backend),
        FilterKind::Asin => AsinImageFilter::new().apply_native(&image, &backend),
        FilterKind::Acos => AcosImageFilter::new().apply_native(&image, &backend),
        FilterKind::BoundedReciprocal => {
            BoundedReciprocalImageFilter::new().apply_native(&image, &backend)
        }
        FilterKind::Mean { radius } => MeanImageFilter::new(*radius).apply_native(&image, &backend),
        FilterKind::GrayscaleErode { radius } => {
            GrayscaleErosion::new(*radius).apply_native(&image, &backend)
        }
        FilterKind::GrayscaleDilate { radius } => {
            GrayscaleDilation::new(*radius).apply_native(&image, &backend)
        }
        FilterKind::GrayscaleClosing { radius } => {
            GrayscaleClosingFilter::new(*radius).apply_native(&image, &backend)
        }
        FilterKind::GrayscaleOpening { radius } => {
            GrayscaleOpeningFilter::new(*radius).apply_native(&image, &backend)
