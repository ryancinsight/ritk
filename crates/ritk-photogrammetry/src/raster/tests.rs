use super::*;

#[test]
fn orientation_normal_and_all_transforms_preserve_dimensions_and_pixels() {
    let src = RgbImage::from_fn(4, 3, |x, y| {
        [x as u8 * 50, y as u8 * 70, (x + y) as u8 * 30]
    });
    assert_eq!(src.apply_orientation(Orientation::Normal), src);
    for orient in [
        Orientation::Normal,
        Orientation::MirrorHorizontal,
        Orientation::RotateHalf,
        Orientation::MirrorVertical,
        Orientation::Transpose,
        Orientation::RotateClockwise,
        Orientation::Transverse,
        Orientation::RotateCounterClockwise,
    ] {
        let out = src.apply_orientation(orient);
        if orient.swaps_axes() {
            assert_eq!(out.dimensions(), (3, 4));
        } else {
            assert_eq!(out.dimensions(), (4, 3));
        }
    }
    let rot90 = src.apply_orientation(Orientation::RotateClockwise);
    assert_eq!(rot90.get_pixel(2, 0), src.get_pixel(0, 0));
    assert_eq!(rot90.get_pixel(0, 3), src.get_pixel(3, 2));
}

#[test]
fn grayscale_and_resizers_preserve_constant_values() {
    let rgb = RgbImage::from_pixel(32, 24, [100, 150, 200]);
    let g = rgb.to_gray();
    assert_eq!(g.dimensions(), (32, 24));
    assert!(g.as_raw().iter().all(|&v| v == 143));

    let tri = rgb.resize_triangle(16, 12);
    assert_eq!(tri.dimensions(), (16, 12));
    assert!(tri.pixels().all(|p| p == [100, 150, 200]));

    let area = rgb.resize_area(11, 9);
    assert_eq!(area.dimensions(), (11, 9));
    assert!(area.pixels().all(|p| p == [100, 150, 200]));

    let gt = g.resize_triangle(10, 8);
    assert_eq!(gt.dimensions(), (10, 8));
    assert!(gt.as_raw().iter().all(|&v| v == 143));
}

#[test]
fn encode_png_roundtrips_through_consus_raster() {
    let rgb = RgbImage::from_fn(8, 6, |x, y| [(x * 30) as u8, (y * 40) as u8, 128]);
    let png = rgb.encode_png();
    let decoded = consus_raster::png::decode_rgba(
        &png,
        consus_raster::DecodeLimits {
            max_encoded_bytes: 1 << 20,
            max_dimension: 1024,
            max_pixels: 1 << 20,
            max_working_bytes: 4 << 20,
        },
    )
    .expect("decode_rgba succeeds");
    assert_eq!(decoded.dimensions(), (8, 6));
    assert_eq!(decoded.get_pixel(0, 0), [0, 0, 128, 255]);
    assert_eq!(decoded.get_pixel(7, 5), [210, 200, 128, 255]);
}

#[test]
fn packed_rgb_transfer_preserves_allocation() {
    let pixels = vec![37; 18];
    let address = pixels.as_ptr();
    let image = RgbImage::from_raw(3, 2, pixels).expect("packed image");
    let transferred = image.into_raw();
    assert_eq!(transferred.as_ptr(), address);
    assert_eq!(transferred, [37; 18]);
}
