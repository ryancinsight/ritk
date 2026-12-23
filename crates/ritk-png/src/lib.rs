//! Native PNG single-slice, sequential-volume, and RGB image I/O, reading
//! and writing.

use anyhow::{Context, Result};
use coeus_core::ComputeBackend;
use image::{DynamicImage, ImageFormat};
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

mod color;
mod write;

pub use color::{
    read_png_color_series, read_png_color_to_volume, PngColorReader, PngColorSeriesReader,
};
pub use write::{encode_png_slice, window_bounds, write_png, write_png_volume};

/// Reads a grayscale PNG into a native image shaped `[1, height, width]`.
///
/// Samples keep their stored values: 0..=255 for 8-bit PNGs and 0..=65535
/// for 16-bit ones. A colour PNG is converted to luminance at its own depth.
pub fn read_png_to_image<B, P>(path: P, backend: &B) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
    P: AsRef<Path>,
{
    let (pixels, dimensions) = decode_png_single(path.as_ref())?;
    image_from_flat_pixels(pixels, dimensions, backend)
}

/// Reads a naturally sorted directory of grayscale PNGs into `[depth, height, width]`.
///
/// Samples keep their stored 8- or 16-bit values, as [`read_png_to_image`].
pub fn read_png_series<B, P>(path: P, backend: &B) -> Result<Image<f32, B, 3>>
where
    B: ComputeBackend,
    P: AsRef<Path>,
{
    let (pixels, dimensions) = decode_png_series(path.as_ref())?;
    image_from_flat_pixels(pixels, dimensions, backend)
}

fn decode_png_single(path: &Path) -> Result<(Vec<f32>, [usize; 3])> {
    let image = open_png(path)?;
    let (width, height) = (image.width(), image.height());
    let mut pixels = Vec::new();
    append_gray_pixels(&mut pixels, &image)?;
    let width_usize = usize::try_from(width).context("PNG width fits usize")?;
    let height_usize = usize::try_from(height).context("PNG height fits usize")?;
    Ok((pixels, [1, height_usize, width_usize]))
}

fn decode_png_series(directory: &Path) -> Result<(Vec<f32>, [usize; 3])> {
    let files = sorted_png_files(directory)?;
    let first = open_png(&files[0])?;
    let (width, height) = (first.width(), first.height());
    let mut pixels = Vec::new();
    append_gray_pixels(&mut pixels, &first)?;
    for file in &files[1..] {
        let image = open_png(file)?;
        let (actual_width, actual_height) = (image.width(), image.height());
        if (actual_width, actual_height) != (width, height) {
            anyhow::bail!(
                "PNG size mismatch: {} is {actual_width}x{actual_height} but expected {width}x{height}",
                file.display()
            );
        }
        append_gray_pixels(&mut pixels, &image)?;
    }
    let width_usize = usize::try_from(width).context("PNG width fits usize")?;
    let height_usize = usize::try_from(height).context("PNG height fits usize")?;
    Ok((pixels, [files.len(), height_usize, width_usize]))
}

pub(crate) fn open_png(path: &Path) -> Result<DynamicImage> {
    let file =
        File::open(path).with_context(|| format!("failed to open PNG: {}", path.display()))?;
    image::load(BufReader::new(file), ImageFormat::Png)
        .with_context(|| format!("failed to decode PNG: {}", path.display()))
}

/// Append the grayscale samples of `image` at their stored bit depth.
///
/// A 16-bit PNG (`Luma16`, `LumaA16`, and 16-bit colour) keeps its `u16`
/// sample values; narrowing it through `to_luma8` would map each sample to
/// `round(v * 255 / 65535)`. 8-bit images keep their `u8` values. Colour images
/// are converted to luminance at their own depth (`image`'s Rec. 709 weights)
/// and alpha is dropped.
fn append_gray_pixels(output: &mut Vec<f32>, image: &DynamicImage) -> Result<()> {
    let sixteen_bit = image.color().bytes_per_pixel() / image.color().channel_count() == 2;
    if sixteen_bit {
        append_samples(output, image.to_luma16().as_raw())
    } else {
        append_samples(output, image.to_luma8().as_raw())
    }
}

/// The native image stores binary32. All integers through 2^16-1 fit
/// its 24-bit significand, so each channel conversion is exact.
fn append_samples<T: Copy + Into<f32>>(output: &mut Vec<f32>, samples: &[T]) -> Result<()> {
    output
        .try_reserve(samples.len())
        .context("PNG pixel allocation failed")?;
    output.extend(samples.iter().copied().map(Into::into));
    Ok(())
}

fn image_from_flat_pixels<B: ComputeBackend>(
    pixels: Vec<f32>,
    dimensions: [usize; 3],
    backend: &B,
) -> Result<Image<f32, B, 3>> {
    Image::from_flat_on(
        pixels,
        dimensions,
        Point::new([0.0; 3]),
        Spacing::new([1.0; 3]),
        Direction::identity(),
        backend,
    )
}

pub(crate) fn sorted_png_files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(directory)
        .with_context(|| format!("failed to read directory: {}", directory.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        })
        .collect();
    if files.is_empty() {
        anyhow::bail!("no PNG files found in {}", directory.display());
    }
    files.sort_by(|left, right| {
        natural_cmp(
            left.file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or(""),
            right
                .file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or(""),
        )
    });
    Ok(files)
}

/// Backend-bound grayscale PNG reader.
pub struct PngReader<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> PngReader<B> {
    /// Creates a single-slice reader on `backend`.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Reads one grayscale PNG.
    pub fn read_image<P: AsRef<Path>>(&self, path: P) -> Result<Image<f32, B, 3>> {
        read_png_to_image(path, &self.backend)
    }
}

/// Backend-bound grayscale PNG series reader.
pub struct PngSeriesReader<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> PngSeriesReader<B> {
    /// Creates a series reader on `backend`.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Reads a naturally sorted grayscale PNG series.
    pub fn read_image<P: AsRef<Path>>(&self, path: P) -> Result<Image<f32, B, 3>> {
        read_png_series(path, &self.backend)
    }
}

fn natural_cmp(left: &str, right: &str) -> std::cmp::Ordering {
    let mut left_chars = left.chars().peekable();
    let mut right_chars = right.chars().peekable();
    loop {
        match (left_chars.peek(), right_chars.peek()) {
            (Some(&left_char), Some(&right_char))
                if left_char.is_ascii_digit() && right_char.is_ascii_digit() =>
            {
                let left_digits: String = left_chars
                    .clone()
                    .take_while(char::is_ascii_digit)
                    .collect();
                let right_digits: String = right_chars
                    .clone()
                    .take_while(char::is_ascii_digit)
                    .collect();
                let left_significant = left_digits.trim_start_matches('0');
                let right_significant = right_digits.trim_start_matches('0');
                let left_significant = if left_significant.is_empty() {
                    "0"
                } else {
                    left_significant
                };
                let right_significant = if right_significant.is_empty() {
                    "0"
                } else {
                    right_significant
                };
                let numeric_order = left_significant
                    .len()
                    .cmp(&right_significant.len())
                    .then_with(|| left_significant.cmp(right_significant));
                if numeric_order != std::cmp::Ordering::Equal {
                    return numeric_order;
                }
                let length_order = left_digits.len().cmp(&right_digits.len());
                left_chars.nth(left_digits.len() - 1);
                right_chars.nth(right_digits.len() - 1);
                if length_order != std::cmp::Ordering::Equal {
                    return length_order;
                }
            }
            (Some(left_char), Some(right_char)) => {
                let order = left_char.cmp(right_char);
                if order != std::cmp::Ordering::Equal {
                    return order;
                }
                left_chars.next();
                right_chars.next();
            }
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (None, None) => return std::cmp::Ordering::Equal,
        }
    }
}

/// Backend-bound grayscale PNG writer.
///
/// The counterpart of [`PngReader`]: PNG could be read but not written before
/// this, which left the format usable in one direction only.
pub struct PngWriter<B: ComputeBackend> {
    _backend: std::marker::PhantomData<B>,
}

impl<B: ComputeBackend> Default for PngWriter<B> {
    fn default() -> Self {
        Self {
            _backend: std::marker::PhantomData,
        }
    }
}

impl<B: ComputeBackend> PngWriter<B> {
    /// Writes one `[1, rows, cols]` slice to `path`.
    pub fn write_image<P: AsRef<Path>>(&self, image: &Image<f32, B, 3>, path: P) -> Result<()>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        write_png(image, path)
    }

    /// Writes a `[depth, rows, cols]` volume as a directory of slices.
    pub fn write_volume<P: AsRef<Path>>(&self, image: &Image<f32, B, 3>, directory: P) -> Result<()>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        write_png_volume(image, directory)
    }
}

#[cfg(test)]
mod tests {
    use super::natural_cmp;
    use anyhow::Result;
    use coeus_core::SequentialBackend;
    use std::cmp::Ordering;
    use std::path::Path;
    use tempfile::tempdir;

    fn write_gray_png(path: &Path, width: u32, height: u32, pixels: &[u8]) {
        let image = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("test image dimensions must match pixel count");
        image
            .save_with_format(path, image::ImageFormat::Png)
            .expect("test PNG write must succeed");
    }

    fn write_gray_jpeg(path: &Path) {
        image::GrayImage::from_raw(1, 1, vec![42])
            .expect("invariant: one grayscale sample forms a one-pixel image")
            .save_with_format(path, image::ImageFormat::Jpeg)
            .expect("test JPEG write must succeed");
    }

    #[test]
    fn single_slice_preserves_values_and_metadata() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("slice.png");
        write_gray_png(&path, 3, 2, &[10, 20, 30, 40, 50, 60]);

        let backend = SequentialBackend;
        let image = crate::read_png_to_image(&path, &backend)?;

        assert_eq!(image.shape(), [1, 2, 3]);
        assert_eq!(image.data_slice()?, &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        assert_eq!(image.origin().to_array(), [0.0; 3]);
        assert_eq!(image.spacing().to_array(), [1.0; 3]);
        Ok(())
    }

    /// A 16-bit grayscale PNG keeps its stored samples (issue #1219), as
    /// Pillow's `I;16` mode returns them, instead of the `v * 255 / 65535`
    /// codes `to_luma8` produced.
    #[test]
    fn sixteen_bit_grayscale_keeps_stored_samples() -> Result<()> {
        let directory = tempdir()?;
        let values: Vec<u16> = vec![0, 1, 255, 256, 1000, 1023, 1024, 40000];
        let image = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(4, 2, values.clone())
            .expect("dimensions match");
        let path = directory.path().join("ct16.png");
        image.save_with_format(&path, image::ImageFormat::Png)?;
        let expected: Vec<f32> = values.iter().copied().map(f32::from).collect();

        let single = crate::read_png_to_image(&path, &SequentialBackend)?;
        assert_eq!(single.shape(), [1, 2, 4]);
        assert_eq!(single.data_slice()?, expected.as_slice());

        let series = crate::read_png_series(directory.path(), &SequentialBackend)?;
        assert_eq!(series.data_slice()?, expected.as_slice());
        Ok(())
    }

    #[test]
    fn grayscale_reader_rejects_jpeg_content_for_any_extension() -> Result<()> {
        let directory = tempdir()?;
        for name in ["image.jpg", "image.png"] {
            let path = directory.path().join(name);
            write_gray_jpeg(&path);

            let error = crate::read_png_to_image(&path, &SequentialBackend)
                .expect_err("JPEG content must not pass the PNG reader");

            assert!(error.to_string().contains("failed to decode PNG"));
        }
        Ok(())
    }

    #[test]
    fn read_png_series_natural_sorts_and_stacks_slices() -> anyhow::Result<()> {
        let dir = tempdir()?;
        write_gray_png(&dir.path().join("slice10.png"), 2, 1, &[10, 11]);
        write_gray_png(&dir.path().join("slice2.png"), 2, 1, &[2, 3]);
        write_gray_png(&dir.path().join("slice1.png"), 2, 1, &[1, 4]);

        let backend = SequentialBackend;
        let image = crate::read_png_series(dir.path(), &backend)?;

        assert_eq!(image.shape(), [3, 1, 2]);
        assert_eq!(image.data_slice()?, &[1.0, 4.0, 2.0, 3.0, 10.0, 11.0]);
        Ok(())
    }

    #[test]
    fn read_png_series_rejects_dimension_mismatch() -> anyhow::Result<()> {
        let dir = tempdir()?;
        write_gray_png(&dir.path().join("slice1.png"), 2, 1, &[1, 2]);
        write_gray_png(&dir.path().join("slice2.png"), 1, 1, &[3]);

        let backend = SequentialBackend;
        let result = crate::read_png_series(dir.path(), &backend);
        let msg = match result {
            Ok(_) => panic!("mismatched PNG dimensions must fail"),
            Err(err) => format!("{err:?}"),
        };

        assert!(
            msg.contains("PNG size mismatch"),
            "error must name the dimension mismatch, got: {msg}"
        );

        Ok(())
    }

    #[test]
    fn natural_order_compares_embedded_decimal_runs() {
        assert_eq!(natural_cmp("slice2", "slice10"), Ordering::Less);
        assert_eq!(natural_cmp("slice10", "slice2"), Ordering::Greater);
        assert_eq!(natural_cmp("slice2", "slice02"), Ordering::Less);
    }

    #[test]
    fn read_png_is_backend_consistent_single_and_series() -> anyhow::Result<()> {
        use coeus_core::{MoiraiBackend, SequentialBackend};

        let dir = tempdir()?;
        let single = dir.path().join("slice.png");
        write_gray_png(&single, 3, 2, &[10, 20, 30, 40, 50, 60]);
        let parallel = MoiraiBackend::new();

        let par = crate::read_png_to_image(&single, &parallel)?;
        let seq = crate::read_png_to_image(&single, &SequentialBackend)?;
        assert_eq!(seq.shape(), par.shape());
        assert_eq!(seq.data_slice()?, par.data_slice()?);

        let series_dir = tempdir()?;
        write_gray_png(&series_dir.path().join("s1.png"), 2, 1, &[1, 4]);
        write_gray_png(&series_dir.path().join("s2.png"), 2, 1, &[2, 3]);
        let par_series = crate::read_png_series(series_dir.path(), &parallel)?;
        let seq_series = crate::read_png_series(series_dir.path(), &SequentialBackend)?;
        assert_eq!(seq_series.shape(), par_series.shape());
        assert_eq!(
            natural_cmp("slice99999999999999999999", "slice100000000000000000000"),
            Ordering::Less
        );
        Ok(())
    }
}
