//! Verify the stored mask against independent analytical sample values.
use super::*;
use crate::{ImageReadBudgetError, ImageReadResource};
use htj2k::{
    codestream::Encoder,
    types::{Point, Size},
};

fn traced() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

fn native_tiled() -> anyhow::Result<Vec<u8>> {
    // Match gray(), but encode multiple tiles whose output rows are interleaved.
    let mut encoder = Encoder::new();
    let siz = encoder.access_siz_mut()?;
    siz.set_image_extent(Point::new(35, 33));
    siz.set_tile_size(Size::new(16, 16));
    siz.set_num_components(1);
    siz.set_component(0, Point::new(1, 1), 12, false)?;
    let cod = encoder.access_cod_mut()?;
    cod.set_num_decomposition(0)?;
    cod.set_reversible(true);
    let mut bytes = Vec::new();
    encoder.write_headers(&mut bytes, &[])?;
    for y in 0..33 {
        let (_, row) = encoder.exchange()?.expect("one row per image line");
        assert_eq!(row.len(), 35);
        for (x, sample) in row.iter_mut().enumerate() {
            *sample = i32::try_from(gray(y * 35 + x))?;
        }
    }
    assert!(encoder.exchange()?.is_none(), "no extra row");
    encoder.flush(&mut bytes)?;
    Ok(bytes)
}

#[test]
fn stored_mask_uses_image_indices_and_charges_only_live_bits() -> anyhow::Result<()> {
    let _trace = traced();
    let _arrange = tracing::info_span!("arrange").entered();
    let tiled = native_tiled()?;
    let ht = Jpeg2000Profile::HighThroughput(HtJ2kProfile::Lossless);
    let part1 = Jpeg2000Profile::Part1 {
        lossless_only: true,
    };
    let layout = PixelLayout {
        rescale_slope: 0.5,
        rescale_intercept: 4.0,
        ..layout()
    };
    let samples = layout.samples_per_frame()?;
    let values_only = 4 * u64::try_from(samples)?;
    let total = values_only + 8 * u64::try_from(samples.div_ceil(64))?;
    let budget = |bytes| ImageReadBudget::new(8192, bytes, 1);
    let range = 120..=260;
    let expected_flags: Vec<_> = (0..samples).map(|i| range.contains(&gray(i))).collect();
    let expected_values = (0..samples)
        .map(|i| Ok(f32::from(u16::try_from(gray(i))?) * 0.5 + 4.0))
        .collect::<anyhow::Result<Vec<_>>>()?;
    drop(_arrange);

    for (stream, profile, native, tiles) in [
        (tiled.as_slice(), ht, true, 9),
        (fixture!("ht-tiles.j2c"), ht, false, 4),
        (fixture!("classic-LRCP.j2c"), part1, false, 1),
    ] {
        let _act = tracing::info_span!("act", native).entered();
        let organization = organization::inspect(stream, layout, profile)?;
        let (values, mask) =
            decode_jpeg2000_with_padding(stream, layout, budget(total)?, profile, range.clone())?;
        let (_, absent) =
            decode_jpeg2000_with_padding(stream, layout, budget(values_only)?, profile, -2..=-1)?;
        let ordinary = decode_jpeg2000_with_profile(stream, layout, budget(values_only)?, profile)?;
        let short = decode_jpeg2000_with_padding(
            stream,
            layout,
            budget(total - 1)?,
            profile,
            range.clone(),
        );
        drop(_act);

        let _assert = tracing::info_span!("assert", native).entered();
        assert_eq!(organization.scalar_packets, native);
        assert_eq!(organization.tiles.len(), tiles);
        assert_eq!(values, expected_values);
        assert_eq!(ordinary, values);
        assert!(absent.is_empty());
        assert_eq!(absent.is_padding(0), Some(false));
        assert_eq!(mask.is_padding(samples), None);
        for (index, &expected) in expected_flags.iter().enumerate() {
            assert_eq!(mask.is_padding(index), Some(expected), "pixel {index}");
        }
        assert!(matches!(
            short,
            Err(Jpeg2000DecodeError::Budget {
                source: ImageReadBudgetError::Exceeded {
                    resource: ImageReadResource::DecodedBytes, actual, maximum,
                },
            }) if actual == total && maximum == total - 1
        ));
    }
    Ok(())
}

#[test]
fn padding_distinguishes_wide_signed_samples_with_equal_display_bits() -> anyhow::Result<()> {
    let _trace = traced();
    let _arrange = tracing::info_span!("arrange").entered();
    let stream = fixture!("ht-deep-basic.j2c");
    let profile = Jpeg2000Profile::HighThroughput(HtJ2kProfile::Lossless);
    let layout = PixelLayout {
        bits_allocated: 32,
        bits_stored: 30,
        pixel_representation: PixelSignedness::Unsigned, // codestream controls signedness
        rescale_slope: 1.5,
        rescale_intercept: -0.5,
        ..layout()
    };
    let stored = -(1i64 << 27) - 1;
    // Exact affine = -(3·2^26 + 2), rounding to the nearest multiple of 16.
    let calibrated = -201_326_592.0_f32;
    drop(_arrange);

    let (values, mask) = tracing::info_span!("act").in_scope(|| {
        decode_jpeg2000_with_padding(
            stream,
            layout,
            ImageReadBudget::DEFAULT,
            profile,
            stored..=stored,
        )
    })?;
    let (cancelled, same_mask) =
        tracing::info_span!("act", case = "wide affine").in_scope(|| {
            decode_jpeg2000_with_padding(
                stream,
                PixelLayout {
                    rescale_slope: 1.0,
                    rescale_intercept: 134_217_728.0, // 2^27, cancels the high part.
                    ..layout
                },
                ImageReadBudget::DEFAULT,
                profile,
                stored..=stored,
            )
        })?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!([cancelled[1], cancelled[3]], [-1.0, -3.0]);
    assert_eq!(mask, same_mask, "calibration does not influence the mask");
    assert_eq!(values[1].to_bits(), calibrated.to_bits());
    assert_eq!(
        values[1].to_bits(),
        values[3].to_bits(),
        "display collision"
    );
    assert_eq!(mask.is_padding(1), Some(true));
    assert_eq!(mask.is_padding(3), Some(false), "distinct stored integer");
    assert_eq!(mask.is_padding(0), Some(false), "opposite sign");
    Ok(())
}
