use std::path::Path;

use anyhow::{bail, Context, Result};
use coeus_core::ComputeBackend;
use image::{DynamicImage, GenericImageView};
use ritk_image::RgbVolume;
use ritk_spatial::{Direction, Point, Spacing};

use crate::{open_png, sorted_png_files};

const RGB_CHANNELS: usize = 3;

/// Reads one RGB PNG into a native RGB volume shaped `[1, height, width, 3]`.
///
/// Interleaved RGB channels preserve their unsigned 8- or 16-bit codes.
/// Alpha and grayscale formats require an explicit conversion by the caller.
pub fn read_png_color_to_volume<B, P>(path: P, backend: &B) -> Result<RgbVolume<f32, B>>
where
    B: ComputeBackend,
    P: AsRef<Path>,
{
    let image = open_png(path.as_ref())?;
    let (width, height) = image.dimensions();
    let width_usize = usize::try_from(width).context("PNG width fits usize")?;
    let height_usize = usize::try_from(height).context("PNG height fits usize")?;
    let mut pixels = Vec::new();
    append_rgb_pixels(&mut pixels, &image)?;
    rgb_volume_from_flat_pixels(pixels, [1, height_usize, width_usize], backend)
}

/// Reads a naturally sorted directory of RGB PNGs into a native RGB volume.
///
/// Each slice retains its own channel codes, even in a mixed-depth series.
pub fn read_png_color_series<B, P>(path: P, backend: &B) -> Result<RgbVolume<f32, B>>
where
    B: ComputeBackend,
    P: AsRef<Path>,
{
    let files = sorted_png_files(path.as_ref())?;
    let first = open_png(&files[0])?;
    let (width, height) = first.dimensions();
    let mut pixels = Vec::new();
    append_rgb_pixels(&mut pixels, &first)?;
    for file in &files[1..] {
        let image = open_png(file)?;
        let (actual_width, actual_height) = image.dimensions();
        if (actual_width, actual_height) != (width, height) {
            bail!(
                "PNG RGB size mismatch: {} is {actual_width}x{actual_height} but expected {width}x{height}",
                file.display()
            );
        }
        append_rgb_pixels(&mut pixels, &image)?;
    }
    let width_usize = usize::try_from(width).context("PNG width fits usize")?;
    let height_usize = usize::try_from(height).context("PNG height fits usize")?;
    rgb_volume_from_flat_pixels(pixels, [files.len(), height_usize, width_usize], backend)
}

/// Backend-bound RGB PNG reader.
pub struct PngColorReader<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> PngColorReader<B> {
    /// Creates a single-slice color reader on `backend`.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Reads one RGB PNG.
    pub fn read_volume<P: AsRef<Path>>(&self, path: P) -> Result<RgbVolume<f32, B>> {
        read_png_color_to_volume(path, &self.backend)
    }
}

/// Backend-bound RGB PNG series reader.
pub struct PngColorSeriesReader<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> PngColorSeriesReader<B> {
    /// Creates a color-series reader on `backend`.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Reads a naturally sorted RGB PNG series.
    pub fn read_volume<P: AsRef<Path>>(&self, path: P) -> Result<RgbVolume<f32, B>> {
        read_png_color_series(path, &self.backend)
    }
}

fn append_rgb_pixels(output: &mut Vec<f32>, image: &DynamicImage) -> Result<()> {
    // No intermediate display image. Both RGB variants already have
    // row-major interleaved storage in the decoded channel precision.
    match image {
        DynamicImage::ImageRgb8(rgb) => append_samples(output, rgb.as_raw()),
        DynamicImage::ImageRgb16(rgb) => append_samples(output, rgb.as_raw()),
        _ => bail!(
            "PNG RGB color loader supports only Rgb8 and Rgb16, decoded as {:?}",
            image.color()
        ),
    }
}

/// The native image stores binary32. All integers through 2^16-1 fit
/// its 24-bit significand, so each channel conversion is exact.
fn append_samples<T: Copy + Into<f32>>(output: &mut Vec<f32>, samples: &[T]) -> Result<()> {
    output
        .try_reserve(samples.len())
        .context("PNG RGB volume allocation failed")?;
    output.extend(samples.iter().copied().map(Into::into));
    Ok(())
}

fn rgb_volume_from_flat_pixels<B: ComputeBackend>(
    pixels: Vec<f32>,
    spatial_shape: [usize; 3],
    backend: &B,
) -> Result<RgbVolume<f32, B>> {
    let expected = spatial_shape
        .into_iter()
        .chain([RGB_CHANNELS])
        .try_fold(1usize, |product, dimension| product.checked_mul(dimension))
        .context("PNG RGB volume shape overflow")?;
    if pixels.len() != expected {
        bail!(
            "PNG RGB pixel count {} does not match spatial shape {spatial_shape:?} with three channels",
            pixels.len()
        );
    }
    RgbVolume::from_flat_on(
        pixels,
        spatial_shape,
        Point::new([0.0; 3]),
        Spacing::new([1.0; 3]),
        Direction::identity(),
        backend,
    )
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;
    use coeus_core::SequentialBackend;
    use image::{GrayImage, Luma, RgbImage};
    use tempfile::tempdir;

    fn write_rgb_png(path: &Path, width: u32, height: u32, pixels: &[u8]) {
        RgbImage::from_raw(width, height, pixels.to_vec())
            .expect("invariant: test dimensions match RGB pixel count")
            .save_with_format(path, image::ImageFormat::Png)
            .expect("test RGB PNG write must succeed");
    }

    fn write_rgb_jpeg(path: &Path) {
        RgbImage::from_raw(1, 1, vec![10, 20, 30])
            .expect("invariant: three samples form one RGB pixel")
            .save_with_format(path, image::ImageFormat::Jpeg)
            .expect("test RGB JPEG write must succeed");
    }

    #[test]
    fn color_slice_preserves_interleaved_samples() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("rgb.png");
        write_rgb_png(&path, 2, 1, &[255, 0, 0, 0, 128, 255]);
        let volume = read_png_color_to_volume(&path, &SequentialBackend)?;
        assert_eq!(volume.shape(), [1, 1, 2, 3]);
        assert_eq!(
            volume.data_cow_on(&SequentialBackend)?.as_ref(),
            &[255.0, 0.0, 0.0, 0.0, 128.0, 255.0]
        );
        Ok(())
    }

    #[test]
    fn color_reader_rejects_jpeg_content_for_any_extension() -> Result<()> {
        let directory = tempdir()?;
        for name in ["image.jpg", "image.png"] {
            let path = directory.path().join(name);
            write_rgb_jpeg(&path);

            let error = read_png_color_to_volume(&path, &SequentialBackend)
                .expect_err("JPEG content must not pass the PNG color reader");

            assert!(error.to_string().contains("failed to decode PNG"));
        }
        Ok(())
    }

    #[test]
    fn color_series_natural_sorts_slices() -> Result<()> {
        let directory = tempdir()?;
        write_rgb_png(&directory.path().join("slice10.png"), 1, 1, &[10, 11, 12]);
        write_rgb_png(&directory.path().join("slice2.png"), 1, 1, &[2, 3, 4]);
        write_rgb_png(&directory.path().join("slice1.png"), 1, 1, &[1, 5, 9]);
        let volume = read_png_color_series(directory.path(), &SequentialBackend)?;
        assert_eq!(volume.shape(), [3, 1, 1, 3]);
        assert_eq!(
            volume.data_cow_on(&SequentialBackend)?.as_ref(),
            &[1.0, 5.0, 9.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0]
        );
        Ok(())
    }

    #[test]
    fn color_reader_rejects_grayscale_png() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("gray.png");
        let mut image = GrayImage::new(1, 1);
        image.put_pixel(0, 0, Luma([42]));
        image.save_with_format(&path, image::ImageFormat::Png)?;
        let error = read_png_color_to_volume(&path, &SequentialBackend).unwrap_err();
        assert!(error.to_string().contains("supports only Rgb8"));
        Ok(())
    }

    #[test]
    fn color_series_rejects_dimension_mismatch() -> Result<()> {
        let directory = tempdir()?;
        write_rgb_png(&directory.path().join("slice1.png"), 1, 1, &[1, 2, 3]);
        write_rgb_png(
            &directory.path().join("slice2.png"),
            2,
            1,
            &[4, 5, 6, 7, 8, 9],
        );
        let error = read_png_color_series(directory.path(), &SequentialBackend).unwrap_err();
        assert!(error.to_string().contains("PNG RGB size mismatch"));
        Ok(())
    }
}
