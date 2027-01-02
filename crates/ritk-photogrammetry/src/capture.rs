//! Read original camera information directly from JPEGs using Atlas `consus-raster`.
use crate::raster::RgbImage;
use consus_raster::exif::Orientation;
use consus_raster::{jpeg, DecodeLimits, PixelFormat};
use std::io::Read;
use std::path::Path;
use theia_camera::{FocalPrior, Length, Millimeter};

const MAX_ENCODED_BYTES: usize = 64 * 1024 * 1024;
const JPEG_LIMITS: DecodeLimits = DecodeLimits {
    max_encoded_bytes: MAX_ENCODED_BYTES,
    max_dimension: 16_384,
    max_pixels: 64_000_000,
    max_working_bytes: 256 * 1024 * 1024,
};

/// Decoded RGB photograph with optional EXIF lens and camera metadata.
pub struct Photo {
    /// Oriented RGB image pixels.
    pub rgb: RgbImage,
    /// Physical focal length in millimeters, if recorded in EXIF.
    pub focal_mm: Option<f64>,
    /// 35 mm-equivalent focal length in millimeters, if recorded in EXIF.
    pub equivalent_mm: Option<f64>,
    /// Camera model name, if recorded in EXIF.
    pub model: Option<String>,
}

type DecodedRgbMeta = (
    RgbImage,
    Orientation,
    Option<f64>,
    Option<f64>,
    Option<String>,
);

fn read_bounded(reader: impl Read, len: u64) -> Result<Vec<u8>, String> {
    if len > MAX_ENCODED_BYTES as u64 {
        return Err("Unsupported image file size".into());
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len as usize + 1)
        .map_err(|e| e.to_string())?;
    reader
        .take(len + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 != len {
        return Err("Image file size changed during read".into());
    }
    Ok(bytes)
}

fn decode_rgb_with_meta(path: &Path, want_optics: bool) -> Result<DecodedRgbMeta, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("Unsupported image file size".into());
    }
    let bytes = read_bounded(file, meta.len())?;
    let (decoded, tags) =
        jpeg::decode_camera_base(&bytes, JPEG_LIMITS).map_err(|e| e.to_string())?;
    let prior = FocalPrior::from(tags);
    let focal_mm = prior
        .focal
        .map(|f| f.in_unit::<Millimeter>())
        .filter(|f| (0.1..2000.0).contains(f));
    let equivalent_mm = prior.equivalent.map(|f| f.in_unit::<Millimeter>());
    let model = if want_optics {
        tags.model.map(str::to_owned)
    } else {
        None
    };
    drop(bytes);
    let w = decoded.width();
    let h = decoded.height();
    let orient = decoded.orientation();
    let rgb_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "Image dimensions overflow".to_string())?;
    let rgb_bytes = if decoded.format() == PixelFormat::Rgb {
        decoded.into_pixels()
    } else {
        let mut data = Vec::new();
        data.try_reserve_exact(rgb_len).map_err(|e| e.to_string())?;
        match decoded.format() {
            PixelFormat::RgbWide => data.extend(decoded.display_samples()),
            PixelFormat::Gray | PixelFormat::GrayWide => {
                for g in decoded.display_samples() {
                    data.extend_from_slice(&[g, g, g]);
                }
            }
            _ => return Err("Unsupported pixel format".into()),
        }
        data
    };
    let rgb = RgbImage::from_raw(w, h, rgb_bytes)
        .ok_or_else(|| "Decoded buffer length mismatch".to_string())?;
    Ok((rgb, orient, focal_mm, equivalent_mm, model))
}

impl Photo {
    /// Read, orient, and downscale a JPEG photograph to the requested width.
    pub fn read(path: &Path, width: u32) -> Result<Self, String> {
        let (rgb, orient, focal_mm, equivalent_mm, model) = decode_rgb_with_meta(path, true)?;
        let (w, h) = rgb.dimensions();
        if w.min(h) < 64
            || w.max(h) > w.min(h).saturating_mul(3)
            || (w as u64 * h as u64 * 3) > 192_000_000
            || !(128..=4096).contains(&width)
        {
            return Err("Unsupported image size".into());
        }
        let rotate = orient.swaps_axes();
        let factor = (width as f64 / if rotate { h } else { w } as f64).min(1.);
        let scaled = if factor < 1. {
            rgb.resize_triangle(
                (w as f64 * factor).round() as u32,
                (h as f64 * factor).round() as u32,
            )
        } else {
            rgb
        };
        Ok(Self {
            rgb: if orient == Orientation::Normal {
                scaled
            } else {
                scaled.apply_orientation(orient)
            },
            focal_mm,
            equivalent_mm,
            model,
        })
    }

    /// Decode a JPEG, apply its EXIF orientation, and resize width into
    /// `[min_width, max_width]` preserving aspect ratio (with height `>= min_height`).
    pub fn read_oriented_clamped(
        path: &Path,
        max_width: u32,
        min_width: u32,
        min_height: u32,
    ) -> Result<RgbImage, String> {
        let (rgb, orient, _, _, _) = decode_rgb_with_meta(path, false)?;
        let oriented = if orient == Orientation::Normal {
            rgb
        } else {
            rgb.apply_orientation(orient)
        };
        let (ow, oh) = oriented.dimensions();
        let target_w = max_width.min(ow).max(min_width);
        let target_h =
            ((target_w as f64 * oh as f64 / ow.max(1) as f64).round() as u32).max(min_height);
        if target_w == 0
            || target_h == 0
            || target_w.max(target_h) > JPEG_LIMITS.max_dimension
            || u64::from(target_w) * u64::from(target_h) > JPEG_LIMITS.max_pixels as u64
        {
            return Err("Unsupported resized image dimensions".into());
        }
        Ok(if (ow, oh) != (target_w, target_h) {
            oriented.resize_triangle(target_w, target_h)
        } else {
            oriented
        })
    }

    /// Estimate from equivalent focal length or image size without assuming a device.
    pub fn focal_estimate(&self) -> f64 {
        self.focal_estimate_with_sensor(None)
    }

    /// Estimate with an optional active long-axis width supplied by the application.
    pub fn focal_estimate_with_sensor(&self, sensor: Option<Length>) -> f64 {
        let prior = FocalPrior {
            focal: self.focal_mm.map(Length::from_unit::<Millimeter>),
            equivalent: self.equivalent_mm.map(Length::from_unit::<Millimeter>),
        };
        let (w, h) = self.rgb.dimensions();
        prior.estimate(w, h, sensor).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_camera_read_checks_size_and_one_sentinel() {
        let mut input = &b"abcdef"[..];
        assert_eq!(
            read_bounded(&mut input, MAX_ENCODED_BYTES as u64 + 1)
                .expect_err("oversized source must be rejected"),
            "Unsupported image file size"
        );
        assert_eq!(input, b"abcdef");
        assert_eq!(
            read_bounded(&mut input, 2).expect_err("growth sentinel must be rejected"),
            "Image file size changed during read"
        );
        assert_eq!(input, b"def");
        assert_eq!(
            read_bounded(input, 4).expect_err("short read must be rejected"),
            "Image file size changed during read"
        );
        assert_eq!(read_bounded(input, 3).expect("exact length"), b"def");
    }

    #[test]
    fn model_without_exif_directory() {
        let _trace = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .with_test_writer()
                .finish(),
        );
        let arrange = tracing::info_span!("arrange").entered();
        let pixels = vec![128; 256 * 192];
        let jpeg = jpeg::encode_gray(&pixels, 256, 192, 95).expect("encode fixture");
        let mut bytes = vec![255, 216, 255, 225, 0, 34];
        bytes.extend_from_slice(b"Exif\0\0II*\0\x08\0\0\0\x01\0");
        bytes.extend_from_slice(b"\x10\x01\x02\0\x04\0\0\0Z12\0\0\0\0\0");
        bytes.extend_from_slice(&jpeg[2..]);
        let path = std::env::temp_dir().join(format!("ritk_root_{}.jpg", std::process::id()));
        let mut file = std::fs::File::create_new(&path).expect("create fixture");
        std::io::Write::write_all(&mut file, &bytes).expect("write fixture");
        drop(file);
        drop(arrange);
        let result = tracing::info_span!("act").in_scope(|| Photo::read(&path, 128));
        let _ = std::fs::remove_file(path);
        let _assert = tracing::info_span!("assert").entered();
        let mut photo = result.expect("read model-only JPEG");
        assert_eq!(photo.model.as_deref(), Some("Z12"));
        assert!(photo.focal_mm.is_none() && photo.equivalent_mm.is_none());
        photo.focal_mm = Some(4.0);
        photo.equivalent_mm = Some(27.0);
        // Both fractions are exactly representable: 27/36 and 4/8.
        assert_eq!(photo.focal_estimate(), 96.0);
        photo.model = Some("Pixel 10a".into());
        assert_eq!(photo.focal_estimate(), 96.0);
        let span = Length::from_unit::<Millimeter>(8.0);
        assert_eq!(photo.focal_estimate_with_sensor(Some(span)), 64.0);
        for width in [0.0, -8.0, f64::NAN, f64::INFINITY] {
            let invalid = Length::from_unit::<Millimeter>(width);
            assert_eq!(photo.focal_estimate_with_sensor(Some(invalid)), 96.0);
        }
    }

    #[test]
    fn consus_jpeg_roundtrip() {
        let pixels = vec![128u8; 256 * 192];
        let encoded = jpeg::encode_gray(&pixels, 256, 192, 95).expect("encode_gray succeeds");
        let path = std::env::temp_dir().join(format!(
            "ritk_photogrammetry_consus_{}.jpg",
            std::process::id()
        ));
        std::fs::write(&path, &encoded).expect("write temp jpeg");
        let photo = Photo::read(&path, 128).expect("Photo::read succeeds");
        let clamped =
            Photo::read_oriented_clamped(&path, 192, 64, 64).expect("read_oriented_clamped");
        let taller = Photo::read_oriented_clamped(&path, 256, 64, 200);
        let excessive = Photo::read_oriented_clamped(&path, 256, 64, u32::MAX);
        let _ = std::fs::remove_file(&path);
        assert_eq!(taller.expect("height clamp").dimensions(), (256, 200));
        assert_eq!(
            excessive.expect_err("excessive height must be rejected"),
            "Unsupported resized image dimensions"
        );
        assert_eq!(photo.rgb.dimensions(), (128, 96));
        assert_eq!(clamped.dimensions(), (192, 144));
        assert!((photo.rgb.get_pixel(64, 48)[0] as i32 - 128).abs() <= 4);
    }
}
