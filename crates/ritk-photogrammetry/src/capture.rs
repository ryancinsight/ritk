//! Read original camera information directly from JPEGs using Atlas `consus-raster`.
use crate::raster::RgbImage;
use consus_raster::exif::Orientation;
use consus_raster::{jpeg, DecodeLimits, PixelFormat};
use std::path::Path;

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

/// Extract the first APP1 (`0xFFE1`) `Exif\0\0` payload from a JPEG byte slice.
fn extract_exif_app1(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos + 1 < bytes.len() {
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return None;
        }
        let payload = &bytes[pos + 2..pos + seg_len];
        if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
            return Some(payload);
        }
        pos += seg_len;
    }
    None
}

/// EXIF/TIFF offsets are relative to the byte-order marker. Restrict traversal
/// to IFD0 and its single EXIF subdirectory, never follow thumbnail chains.
fn optics(bytes: &[u8]) -> Option<(Option<f64>, Option<f64>, Option<String>)> {
    let b = bytes.strip_prefix(b"Exif\0\0").unwrap_or(bytes);
    let le = match b.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let word = |i: usize| -> Option<u16> {
        let x = b.get(i..i.checked_add(2)?)?.try_into().ok()?;
        Some(if le {
            u16::from_le_bytes(x)
        } else {
            u16::from_be_bytes(x)
        })
    };
    let long = |i: usize| -> Option<u32> {
        let x = b.get(i..i.checked_add(4)?)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(x)
        } else {
            u32::from_be_bytes(x)
        })
    };
    if word(2)? != 42 {
        return None;
    }
    let tag = |offset: usize, id: u16| -> Option<usize> {
        let n = word(offset)? as usize;
        let p = offset.checked_add(2)?;
        if p.checked_add(n * 12)? > b.len() {
            return None;
        }
        (0..n).map(|i| p + i * 12).find(|&i| word(i) == Some(id))
    };
    let root = long(4)? as usize;
    let model = tag(root, 272).and_then(|i| {
        let count = long(i + 4)? as usize;
        if word(i + 2)? != 2 || count > 128 {
            return None;
        }
        let start = if count > 4 {
            long(i + 8)? as usize
        } else {
            i + 8
        };
        Some(
            std::str::from_utf8(b.get(start..start.checked_add(count)?)?)
                .ok()?
                .trim_end_matches('\0')
                .to_owned(),
        )
    });
    let exif = long(tag(root, 34665)? + 8)? as usize;
    let focal = tag(exif, 37386).and_then(|i| {
        if word(i + 2)? != 5 || long(i + 4)? != 1 {
            return None;
        }
        let p = long(i + 8)? as usize;
        let f = long(p)? as f64 / long(p.checked_add(4)?)? as f64;
        (0.1..2000.).contains(&f).then_some(f)
    });
    let equiv = tag(exif, 41989)
        .and_then(|i| word(i + 8))
        .filter(|&v| v > 0)
        .map(f64::from);
    Some((focal, equiv, model))
}

type DecodedRgbMeta = (
    RgbImage,
    Orientation,
    Option<f64>,
    Option<f64>,
    Option<String>,
);

fn decode_rgb_with_meta(path: &Path) -> Result<DecodedRgbMeta, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > MAX_ENCODED_BYTES as u64 {
        return Err("Unsupported image file size".into());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (focal_mm, equivalent_mm, model) = extract_exif_app1(&bytes)
        .and_then(optics)
        .unwrap_or_default();
    let decoded = jpeg::decode(&bytes, JPEG_LIMITS).map_err(|e| e.to_string())?;
    let w = decoded.width();
    let h = decoded.height();
    let orient = decoded.orientation();
    let rgb_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "Image dimensions overflow".to_string())?;
    let mut rgb_bytes = Vec::with_capacity(rgb_len);
    match decoded.format() {
        PixelFormat::Rgb | PixelFormat::RgbWide => {
            rgb_bytes.extend(decoded.display_samples());
        }
        PixelFormat::Gray | PixelFormat::GrayWide => {
            for g in decoded.display_samples() {
                rgb_bytes.extend_from_slice(&[g, g, g]);
            }
        }
        _ => return Err("Unsupported pixel format".into()),
    }
    let rgb = RgbImage::from_raw(w, h, rgb_bytes)
        .ok_or_else(|| "Decoded buffer length mismatch".to_string())?;
    Ok((rgb, orient, focal_mm, equivalent_mm, model))
}

impl Photo {
    /// Read, orient, and downscale a JPEG photograph to the requested width.
    pub fn read(path: &Path, width: u32) -> Result<Self, String> {
        let (rgb, orient, focal_mm, equivalent_mm, model) = decode_rgb_with_meta(path)?;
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
            rgb: scaled.apply_orientation(orient),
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
        let (rgb, orient, _, _, _) = decode_rgb_with_meta(path)?;
        let oriented = rgb.apply_orientation(orient);
        let (ow, oh) = oriented.dimensions();
        let target_w = max_width.min(ow).max(min_width);
        let target_h =
            ((target_w as f64 * oh as f64 / ow.max(1) as f64).round() as u32).max(min_height);
        Ok(if ow != target_w {
            oriented.resize_triangle(target_w, target_h)
        } else {
            oriented
        })
    }

    /// Estimate pinhole focal length in pixels from EXIF metadata or image size.
    pub fn focal_estimate(&self) -> f64 {
        let side = self.rgb.width().max(self.rgb.height()) as f64;
        if let Some(f) = self
            .focal_mm
            .filter(|_| self.model.as_deref() == Some("Pixel 10a"))
        {
            return side * f / 6.4;
        }
        self.equivalent_mm.map_or(side * 0.8, |f| side * f / 36.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_directory() {
        assert!(optics(b"II*\0\xff\xff\xff\xff").is_none());
        assert!(optics(&[]).is_none());
        assert!(extract_exif_app1(&[]).is_none());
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
        let _ = std::fs::remove_file(&path);
        assert_eq!(photo.rgb.dimensions(), (128, 96));
        assert_eq!(clamped.dimensions(), (192, 144));
        assert!((photo.rgb.get_pixel(64, 48)[0] as i32 - 128).abs() <= 4);
    }
}
