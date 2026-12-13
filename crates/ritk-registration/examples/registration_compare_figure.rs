//! Visual comparison of CT↔MR rigid registration: identity (before), native
//! classical mutual-information registration, and the SimpleElastix reference.
//!
//! Renders a mid-axial slice as an RGB overlay (R = CT, G = MR). Aligned
//! anatomy appears yellow/grey; misalignment appears as red/green fringes.
//! The three panels are identity | RITK MI | Elastix.
//!
//! Usage: `cargo run --release -p ritk-registration --example registration_compare_figure --
//! <ct.nii.gz> <mr.nii.gz> <elastix-mr-on-ct.nii.gz> <identity-output.nii.gz>
//! <comparison.png>`.
#![expect(
    clippy::print_stdout,
    reason = "RITK-LINT-1: example/test diagnostic output"
)]

use core::num::NonZeroU64;
use std::ffi::OsString;
use std::path::PathBuf;
use tyche_core::statistics::{EmpiricalProbability, SelectionSample};

use anyhow::{bail, Context, Result};
use coeus_core::SequentialBackend;
use eunomia::convert::IntegerTarget;
use eunomia::FloatElement;
use image::{Rgb, RgbImage};
use ritk_filter::resample::native::{fixed_world_points, resample_moving_at_world};
use ritk_image::Image;
use ritk_io::{
    format::nifti::native::{NiftiReader, NiftiWriter},
    ImageReader, ImageWriter,
};
use ritk_registration::{
    classical::{
        engine::{ClassicalConfig, MutualInformationMetric},
        image_to_leto_volume, index_affine_to_physical, ImageRegistration,
    },
    AffineTransform,
};
use ritk_transform::transform::affine::AtlasAffineTransform;

type Backend = SequentialBackend;

const USAGE: &str = "Usage: registration_compare_figure <ct.nii.gz> <mr.nii.gz> <elastix-mr-on-ct.nii.gz> <identity-output.nii.gz> <comparison.png>";

fn comparison_paths(args: impl IntoIterator<Item = OsString>) -> Result<[PathBuf; 5]> {
    let mut args = args.into_iter();
    let Some(ct) = args.next() else {
        bail!("{USAGE}");
    };
    let Some(mr) = args.next() else {
        bail!("{USAGE}");
    };
    let Some(elastix) = args.next() else {
        bail!("{USAGE}");
    };
    let Some(identity_output) = args.next() else {
        bail!("{USAGE}");
    };
    let Some(comparison_output) = args.next() else {
        bail!("{USAGE}");
    };
    if args.next().is_some() {
        bail!("{USAGE}");
    }
    Ok([
        ct.into(),
        mr.into(),
        elastix.into(),
        identity_output.into(),
        comparison_output.into(),
    ])
}

fn host(image: &Image<f32, Backend, 3>) -> Result<Vec<f32>> {
    Ok(image.data_slice()?.to_vec())
}

/// Normalise an axial slice `z0` of a `[nz, ny, nx]` row-major volume to
/// `[0, 1]` using a robust `[p2, p98]` window.
fn slice_norm(volume: &[f32], shape: [usize; 3], z0: usize) -> Result<Vec<f32>> {
    let [nz, ny, nx] = shape;
    if z0 >= nz {
        bail!("axial slice index {z0} exceeds volume depth {nz}");
    }
    let base = z0
        .checked_mul(ny)
        .and_then(|value| value.checked_mul(nx))
        .context("slice offset overflows usize")?;
    let count = ny
        .checked_mul(nx)
        .context("axial slice voxel count overflows usize")?;
    let slice = volume
        .get(base..base + count)
        .context("volume length does not match declared shape")?;
    let mut sorted: Vec<f32> = slice
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if sorted.is_empty() {
        bail!("cannot normalise an axial slice without finite voxels");
    }
    let hundred = NonZeroU64::MIN.saturating_add(99);
    let [lower, upper] = SelectionSample::new(&mut sorted)?.floor_rank_quantiles([
        EmpiricalProbability::new(2, hundred)?,
        EmpiricalProbability::new(98, hundred)?,
    ]);
    let range = (upper - lower).max(f32::EPSILON);
    Ok(slice
        .iter()
        .map(|value| ((value - lower) / range).clamp(0.0, 1.0))
        .collect())
}

fn normalized_to_u8(value: f32) -> u8 {
    u8::from_truncated(f64::from(value.clamp(0.0, 1.0) * 255.0))
}

fn ncc(fixed: &[f32], moving: &[f32]) -> Result<f64> {
    if fixed.len() != moving.len() || fixed.is_empty() {
        bail!(
            "NCC requires equally sized non-empty volumes, got fixed={} moving={}",
            fixed.len(),
            moving.len()
        );
    }
    let count = f64::from_count(fixed.len());
    let fixed_mean = fixed.iter().copied().map(f64::from).sum::<f64>() / count;
    let moving_mean = moving.iter().copied().map(f64::from).sum::<f64>() / count;
    let (numerator, fixed_energy, moving_energy) =
        fixed.iter().copied().zip(moving.iter().copied()).fold(
            (0.0, 0.0, 0.0),
            |(numerator, fixed_energy, moving_energy), (fixed_value, moving_value)| {
                let fixed_centered = f64::from(fixed_value) - fixed_mean;
                let moving_centered = f64::from(moving_value) - moving_mean;
                (
                    numerator + fixed_centered * moving_centered,
                    fixed_energy + fixed_centered * fixed_centered,
                    moving_energy + moving_centered * moving_centered,
                )
            },
        );
    let denominator = fixed_energy.sqrt() * moving_energy.sqrt();
    if denominator == 0.0 {
        bail!("NCC is undefined for a constant volume");
    }
    Ok(numerator / denominator)
}

fn main() -> Result<()> {
    let [ct_path, mr_path, elastix_path, identity_output, comparison_output] =
        comparison_paths(std::env::args_os().skip(1))?;

    let ct = NiftiReader::new(Backend::default()).read(&ct_path)?;
    let mri = NiftiReader::new(Backend::default()).read(&mr_path)?;
    let shape = ct.shape();
    let [nz, ny, nx] = shape;

    // The existing classical optimizer operates on index-space Leto volumes.
    let fixed_volume = image_to_leto_volume(&ct)?;
    let moving_volume = image_to_leto_volume(&mri)?;
    let registration = ImageRegistration::with_config(
        ClassicalConfig::default(),
        MutualInformationMetric::default(),
    );
    let result = registration.rigid_registration_mutual_info(
        &moving_volume,
        &fixed_volume,
        &AffineTransform::IDENTITY,
    )?;
    let trace = result.transform.as_array()[0]
        + result.transform.as_array()[5]
        + result.transform.as_array()[10];
    let angle_degrees = (((trace - 1.0) / 2.0).clamp(-1.0, 1.0)).acos().to_degrees();
    println!("RITK MI recovered rotation {angle_degrees:.2}°");

    // Convert the index-space result to physical space before native sampling.
    let physical_transform = index_affine_to_physical(&result.transform, &ct, &mri)?;
    let fixed_world = fixed_world_points(&ct);
    let identity = AtlasAffineTransform::<Backend, 3>::identity(None);
    let mr_identity = resample_moving_at_world(&fixed_world, &mri, &identity)?;
    let mr_ritk = resample_moving_at_world(&fixed_world, &mri, &physical_transform)?;
    let mr_elastix = host(&NiftiReader::new(Backend::default()).read(&elastix_path)?)?;

    let identity_image = Image::from_flat_on(
        mr_identity.clone(),
        shape,
        *ct.origin(),
        *ct.spacing(),
        *ct.direction(),
        &Backend::default(),
    )?;
    ImageWriter::write(
        &NiftiWriter::new(Backend::default()),
        &identity_output,
        &identity_image,
    )?;

    let ct_host = host(&ct)?;
    println!(
        "whole-volume NCC(CT, MR): identity {:.4}   RITK MI {:.4}   Elastix {:.4}",
        ncc(&ct_host, &mr_identity)?,
        ncc(&ct_host, &mr_ritk)?,
        ncc(&ct_host, &mr_elastix)?,
    );

    let axial_index = nz / 2;
    let ct_slice = slice_norm(&ct_host, shape, axial_index)?;
    let panels = [
        ("identity", slice_norm(&mr_identity, shape, axial_index)?),
        ("ritk-mi", slice_norm(&mr_ritk, shape, axial_index)?),
        ("elastix", slice_norm(&mr_elastix, shape, axial_index)?),
    ];

    let gap = 8_u32;
    let width = u32::try_from(nx).context("image width exceeds u32")?;
    let height = u32::try_from(ny).context("image height exceeds u32")?;
    let mut figure = RgbImage::from_pixel(width * 3 + gap * 2, height, Rgb([16, 16, 16]));
    for (panel_index, (_, moving_slice)) in panels.iter().enumerate() {
        let x_offset =
            u32::try_from(panel_index).context("panel index exceeds u32")? * (width + gap);
        for y in 0..ny {
            let output_y = u32::try_from(y).context("row index exceeds u32")?;
            for x in 0..nx {
                let output_x = x_offset + u32::try_from(x).context("column index exceeds u32")?;
                let index = y * nx + x;
                figure.put_pixel(
                    output_x,
                    output_y,
                    Rgb([
                        normalized_to_u8(ct_slice[index]),
                        normalized_to_u8(moving_slice[index]),
                        0,
                    ]),
                );
            }
        }
    }
    figure.save(&comparison_output)?;
    println!(
        "wrote registration comparison (panels: identity | RITK MI | Elastix; R=CT, G=MR; axial z={axial_index})"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{comparison_paths, USAGE};
    use std::ffi::OsString;
    use std::path::PathBuf;

    #[test]
    fn accepts_exactly_five_paths() {
        let paths = [
            "ct.nii.gz",
            "mr.nii.gz",
            "elastix.nii.gz",
            "identity.nii.gz",
            "figure.png",
        ]
        .map(OsString::from);
        let parsed = comparison_paths(paths).expect("five paths satisfy the CLI contract");
        assert_eq!(
            parsed,
            [
                PathBuf::from("ct.nii.gz"),
                PathBuf::from("mr.nii.gz"),
                PathBuf::from("elastix.nii.gz"),
                PathBuf::from("identity.nii.gz"),
                PathBuf::from("figure.png"),
            ]
        );
    }

    #[test]
    fn rejects_missing_paths_with_usage() {
        let paths = [
            "ct.nii.gz",
            "mr.nii.gz",
            "elastix.nii.gz",
            "identity.nii.gz",
        ]
        .map(OsString::from);
        let error = comparison_paths(paths).expect_err("four paths are incomplete");
        assert_eq!(error.to_string(), USAGE);
    }

    #[test]
    fn rejects_extra_paths_with_usage() {
        let paths = [
            "ct.nii.gz",
            "mr.nii.gz",
            "elastix.nii.gz",
            "identity.nii.gz",
            "figure.png",
            "unexpected.nii.gz",
        ]
        .map(OsString::from);
        let error = comparison_paths(paths).expect_err("six paths exceed the CLI contract");
        assert_eq!(error.to_string(), USAGE);
    }
}
