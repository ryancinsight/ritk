//! Registered RGBA ownership and isolated release comparison.

use super::*;

#[test]
fn owned_rgba_transfer_preserves_pixels_and_allocation() -> Result<()> {
    let bytes = vec![0, 0, 0, 0, 200, 150, 100, 255];
    let image = crate::render::RgbaImage::new([2, 1], bytes.clone());
    let address = image.pixels().as_ptr();
    let frame = PresentationFrame::from_rgba_image(image)?;
    assert_eq!(frame.rgba().as_ptr(), address);
    assert_eq!(frame, PresentationFrame::from_rgba(2, 1, &bytes)?);
    let empty = crate::render::RgbaImage::new([0, 0], Vec::new());
    assert!(PresentationFrame::from_rgba_image(empty).is_err());
    Ok(())
}

#[test]
#[ignore = "explicit hosted release measurement"]
fn owned_rgba_transfer_release_comparison() -> Result<()> {
    use std::{hint::black_box, time::Instant};

    let mut report = String::from("side,copy_median_ns,transfer_median_ns,bytes\n");
    for side in [512usize, 1024] {
        let bytes: Vec<u8> = (0..side * side * 4).map(|i| (i % 251) as u8).collect();
        let mut copy = Vec::new();
        let mut transfer = Vec::new();
        for index in 0..19 {
            for take in [index % 2 == 0, index % 2 != 0] {
                let image = crate::render::RgbaImage::new([side; 2], bytes.clone());
                let start = Instant::now();
                let frame = if take {
                    PresentationFrame::from_rgba_image(black_box(image))?
                } else {
                    PresentationFrame::from_rgba(
                        side.try_into()?,
                        side.try_into()?,
                        black_box(image.pixels()),
                    )?
                };
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(black_box(frame.rgba()), bytes.as_slice());
                if index > 1 {
                    if take {
                        transfer.push(elapsed);
                    } else {
                        copy.push(elapsed);
                    }
                }
            }
        }
        copy.sort_unstable();
        transfer.sort_unstable();
        use std::fmt::Write as _;
        writeln!(report, "{side},{},{},{}", copy[8], transfer[8], bytes.len())?;
    }
    std::fs::write(std::env::var("RITK_RGBA_COMPARISON")?, report)?;
    Ok(())
}
