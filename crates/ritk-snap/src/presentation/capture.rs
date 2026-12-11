//! PNG encoding of the actual retained Métis framebuffer, independent of the window host.

use anyhow::{Context, Result, anyhow};
use metis_platform::Framebuffer;
use std::path::Path;

pub(super) fn save_capture(framebuffer: &Framebuffer, output: &Path) -> Result<()> {
    let pixel_count =
        usize::try_from(u64::from(framebuffer.width()) * u64::from(framebuffer.height()))
            .map_err(|_| anyhow!("native capture pixel count exceeds usize"))?;
    if framebuffer.pixels().len() != pixel_count {
        return Err(anyhow!(
            "native capture framebuffer storage is inconsistent"
        ));
    }
    let byte_count = pixel_count
        .checked_mul(4)
        .ok_or_else(|| anyhow!("native capture byte count overflows usize"))?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(byte_count)
        .map_err(|_| anyhow!("unable to reserve native capture bytes"))?;
    for packed in framebuffer.pixels() {
        let [alpha, red, green, blue] = packed.to_be_bytes();
        rgba.extend_from_slice(&[red, green, blue, alpha]);
    }
    let pixels = image::RgbaImage::from_raw(framebuffer.width(), framebuffer.height(), rgba)
        .ok_or_else(|| anyhow!("native capture RGBA dimensions do not match the framebuffer"))?;
    pixels
        .save_with_format(output, image::ImageFormat::Png)
        .with_context(|| format!("write native Métis capture to {}", output.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_capture_preserves_packed_channels_alpha_and_row_order() {
        let mut framebuffer = Framebuffer::new(2, 2).expect("allocate framebuffer");
        // Explicit packed ARGB words, including non-opaque and transparent
        // pixels. The expected decoded RGBA bytes below are independent.
        framebuffer.pixels_mut().copy_from_slice(&[
            0xff0b1621,
            0x802c3742,
            0x014d5863,
            0x0065707b,
        ]);
        let directory = tempfile::tempdir().expect("temporary capture directory");
        let output = directory.path().join("capture.png");
        save_capture(&framebuffer, &output).expect("encode framebuffer");
        let bytes = std::fs::read(&output).expect("read encoded PNG");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .expect("decode capture")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(
            decoded.as_raw().as_slice(),
            &[11, 22, 33, 255, 44, 55, 66, 128, 77, 88, 99, 1, 101, 112, 123, 0]
        );
    }

    #[test]
    fn png_capture_reports_unwritable_destination() {
        let framebuffer = Framebuffer::new(1, 1).expect("allocate framebuffer");
        let directory = tempfile::tempdir().expect("temporary capture directory");
        let output = directory.path().join("absent").join("capture.png");
        assert!(save_capture(&framebuffer, &output).is_err());
        assert!(!output.exists());
    }
}
