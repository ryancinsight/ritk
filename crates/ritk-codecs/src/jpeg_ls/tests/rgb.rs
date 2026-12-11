use crate::{decode_jpeg_ls_fragment, PixelLayout, PixelSignedness};

const RGB8_SAMPLE: &[u8] = include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mode2.jls");

fn layout(bits: u16) -> PixelLayout {
    PixelLayout {
        rows: 9,
        cols: 13,
        bits_allocated: if bits <= 8 { 8 } else { 16 },
        bits_stored: bits,
        samples_per_pixel: 3,
        pixel_representation: PixelSignedness::Unsigned,
        rescale_slope: 1.0,
        rescale_intercept: 0.0,
    }
}

#[test]
fn charls_rgb_oracles_all_interleave_modes() -> anyhow::Result<()> {
    macro_rules! qualify {
        ($bits:expr, $name:literal) => {{
            let stream = include_bytes!(concat!(
                "../../../tests/fixtures/jpeg_ls/rgb/",
                $name,
                ".jls"
            ));
            let expected = include_bytes!(concat!(
                "../../../tests/fixtures/jpeg_ls/rgb/",
                $name,
                ".rgb16le"
            ));
            let actual = decode_jpeg_ls_fragment(stream, layout($bits))
                .map_err(|e| anyhow::anyhow!("{}: {e:#}", $name))?;
            assert_eq!(actual.len(), expected.len() / 2, "{}", $name);
            for (index, (a, e)) in actual.into_iter().zip(expected.chunks_exact(2)).enumerate() {
                assert_eq!(
                    a,
                    f32::from(u16::from_le_bytes([e[0], e[1]])),
                    "{} sample {index}",
                    $name
                );
            }
        }};
    }
    qualify!(8, "rgb8-mode0");
    qualify!(8, "rgb8-mode1");
    qualify!(8, "rgb8-mode2");
    qualify!(8, "rgb8-near100-mode1");

    qualify!(12, "rgb12-near2-mode0");
    qualify!(12, "rgb12-near2-mode1");
    qualify!(12, "rgb12-near2-mode2");
    qualify!(16, "rgb16-mode0");
    qualify!(16, "rgb16-mode1");
    qualify!(16, "rgb16-mode2");
    Ok(())
}

#[test]
fn rejects_incomplete_rgb_frame_even_with_eoi_restored() {
    let mut fragment = RGB8_SAMPLE[..RGB8_SAMPLE.len() - 13].to_vec();
    fragment.extend_from_slice(&[0xff, 0xd9]);
    let error =
        decode_jpeg_ls_fragment(&fragment, layout(8)).expect_err("incomplete entropy stream");
    assert!(
        format!("{error:#}").contains("truncated JPEG-LS"),
        "{error:#}"
    );
}

#[test]
fn scan_selectors_route_separate_scans_to_frame_channels() -> anyhow::Result<()> {
    let original = include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mode0.jls");
    let scan_offsets: Vec<_> = original
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| (pair == [0xff, 0xda]).then_some(i))
        .collect();
    let [a, b, c] = scan_offsets[..] else {
        anyhow::bail!("expected three separate scans");
    };
    let end = original.len() - 2;
    let reordered = [
        &original[..a],
        &original[c..end],
        &original[a..b],
        &original[b..c],
        &original[end..],
    ]
    .concat();
    assert_eq!(
        decode_jpeg_ls_fragment(&reordered, layout(8))?,
        decode_jpeg_ls_fragment(original, layout(8))?,
    );
    let mut duplicate = reordered;
    duplicate[a + 5] = original[a + 5];
    let err = decode_jpeg_ls_fragment(&duplicate, layout(8)).expect_err("duplicate channel");
    assert!(format!("{err:#}").contains("duplicate JPEG-LS RGB component"));
    Ok(())
}

#[test]
fn lossless_dicom_rejects_near_lossless_stream() {
    let near = include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb12-near2-mode2.jls");
    let err = crate::jpeg_ls::decode_jpeg_ls_lossless_fragment(near, layout(12))
        .expect_err("near-lossless must not be accepted as lossless");
    assert!(format!("{err:#}").contains("requires NEAR=0"));
}

#[test]
fn jpeg_marker_fill_preserves_rgb_samples() -> anyhow::Result<()> {
    let expected = decode_jpeg_ls_fragment(RGB8_SAMPLE, layout(8))?;
    for marker in [[0xff, 0xd8], [0xff, 0xf7], [0xff, 0xda]] {
        let offset = RGB8_SAMPLE
            .windows(2)
            .position(|pair| pair == marker)
            .expect("CharLS fixture contains the marker");
        let mut padded = RGB8_SAMPLE.to_vec();
        padded.splice(offset..offset, [0xff, 0xff]);
        assert_eq!(decode_jpeg_ls_fragment(&padded, layout(8))?, expected);
    }
    Ok(())
}

#[test]
fn mixed_rgb_scan_groups_match_charls() -> anyhow::Result<()> {
    let expected: Vec<f32> =
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mixed.rgb16le")
            .chunks_exact(2)
            .map(|v| f32::from(u16::from_le_bytes([v[0], v[1]])))
            .collect();
    let streams = [
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mixed-line-then-single.jls")
            .as_slice(),
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mixed-single-then-line.jls")
            .as_slice(),
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mixed-sample-then-single.jls")
            .as_slice(),
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb/rgb8-mixed-single-then-sample.jls")
            .as_slice(),
    ];
    for (case, bytes) in streams.into_iter().enumerate() {
        let actual = decode_jpeg_ls_fragment(bytes, layout(8))
            .map_err(|e| anyhow::anyhow!("mixed scan case {case}: {e:#}"))?;
        assert_eq!(actual, expected, "mixed scan case {case}");
    }
    Ok(())
}
