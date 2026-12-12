//! Tight straight RGBA transfer through the shared Métis framebuffer provider.

use anyhow::{anyhow, Result};
use metis_platform::Framebuffer;

/// Reuse caller-owned storage and delegate channel ordering to Métis.
/// Allocate only when the existing capacity cannot contain the next frame.
pub(super) fn write_tight_rgba(frame: &Framebuffer, bytes: &mut Vec<u8>) -> Result<()> {
    let required = frame.rgba8_byte_count();
    if required > bytes.capacity() {
        bytes
            .try_reserve_exact(required - bytes.len())
            .map_err(|_| anyhow!("unable to reserve framebuffer RGBA staging bytes"))?;
    }
    bytes.resize(required, 0);
    frame.write_rgba8_tight(bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_rgba_channels_and_alpha_survive_reused_storage() {
        let mut frame = Framebuffer::new(2, 2).expect("frame");
        frame
            .pixels_mut()
            .copy_from_slice(&[0xff010203, 0x80040506, 0x01070809, 0x000a0b0c]);
        let mut rgba = Vec::new();
        write_tight_rgba(&frame, &mut rgba).expect("first transfer");
        assert_eq!(
            rgba,
            [1, 2, 3, 255, 4, 5, 6, 128, 7, 8, 9, 1, 10, 11, 12, 0]
        );
        let capacity = rgba.capacity();
        let address = rgba.as_ptr();
        frame.pixels_mut().fill(0x7f102030);
        write_tight_rgba(&frame, &mut rgba).expect("second transfer");
        assert_eq!(rgba.capacity(), capacity);
        assert_eq!(rgba.as_ptr(), address);
        assert_eq!(
            rgba,
            [16, 32, 48, 127, 16, 32, 48, 127, 16, 32, 48, 127, 16, 32, 48, 127]
        );

        let mut smaller = Framebuffer::new(1, 1).expect("smaller frame");
        smaller.pixels_mut()[0] = 0x00090807;
        write_tight_rgba(&smaller, &mut rgba).expect("smaller transfer");
        assert_eq!(rgba, [9, 8, 7, 0]);
        assert_eq!(rgba.capacity(), capacity);
        assert_eq!(rgba.as_ptr(), address);
    }
}
