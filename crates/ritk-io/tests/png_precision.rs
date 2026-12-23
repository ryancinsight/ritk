//! Exercise PNG depth preservation at the downstream I/O boundary.

use coeus_core::SequentialBackend;
use image::{ImageBuffer, Luma, Rgb};
use ritk_io::{read_png_color_to_volume, PngColorReader, PngColorSeriesReader};

#[test]
fn png_precision_preserves_all_channel_codes_and_natural_slice_order() -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let path = root.path().join("frame2.png");
    let codes: Vec<_> = (0..=u16::MAX)
        .flat_map(|code| [code, !code, code.rotate_left(8)])
        .collect();
    ImageBuffer::<Rgb<u16>, _>::from_raw(256, 256, codes.clone())
        .expect("all channel values")
        .save(&path)?;
    image::RgbImage::from_pixel(256, 256, Rgb([1, 128, 255]))
        .save(root.path().join("frame10.png"))?;
    let gray = tempfile::tempdir()?;
    let gray_path = gray.path().join("gray.png");
    let levels: Vec<_> = (0..=u16::MAX).collect();
    ImageBuffer::<Luma<u16>, _>::from_raw(256, 256, levels.clone())
        .expect("all grayscale values")
        .save(&gray_path)?;
    drop(arrange);

    let act = tracing::info_span!("act").entered();
    let single = PngColorReader::new(SequentialBackend).read_volume(&path)?;
    let stack = PngColorSeriesReader::new(SequentialBackend).read_volume(root.path())?;
    let mono = ritk_png::read_png_to_image(&gray_path, &SequentialBackend)?;
    let mono_stack = ritk_png::read_png_series(gray.path(), &SequentialBackend)?;
    let rejected = read_png_color_to_volume(&gray_path, &SequentialBackend);
    drop(act);

    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(single.shape(), [1, 256, 256, 3]);
    assert_eq!(stack.shape(), [2, 256, 256, 3]);
    // Every unsigned 16-bit code is exactly representable in binary32.
    let expected = codes.iter().copied().map(f32::from).collect::<Vec<_>>();
    assert_eq!(single.data_cow_on(&SequentialBackend)?.as_ref(), expected);
    let stacked = stack.data_cow_on(&SequentialBackend)?;
    let (wide, narrow) = stacked.split_at(codes.len());
    assert_eq!(wide, expected);
    assert!(narrow.chunks_exact(3).all(|rgb| rgb == [1.0, 128.0, 255.0]));
    for image in [&mono, &mono_stack] {
        assert_eq!(image.shape(), [1, 256, 256]);
        assert!(image
            .data_cow_on(&SequentialBackend)?
            .iter()
            .copied()
            .eq(levels.iter().copied().map(f32::from)));
    }
    let error = rejected.expect_err("grayscale cannot enter the RGB reader");
    assert_eq!(
        error.root_cause().to_string(),
        "PNG RGB color loader supports only Rgb8 and Rgb16, decoded as L16"
    );
    Ok(())
}
