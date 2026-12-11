//! Three-component JPEG-LS scans, normalized to pixel-interleaved RGB.

use anyhow::{bail, ensure, Context, Result};

use super::{
    bitstream::BitReader,
    parser::{next_rgb_marker, parse_sos},
    reconstruction::ReconstructionRows,
    sample_limits::maximum_near_for_precision,
    scan::Scan,
    InterleaveMode, JpegLsDecoder,
};
use crate::{dimensions::checked_pixel_count, PixelLayout};

pub(super) fn decode_rgb(
    decoder: &mut JpegLsDecoder,
    mut data: &[u8],
    layout: PixelLayout,
    lossless: bool,
) -> Result<Vec<f32>> {
    ensure!(
        decoder.components.len() == 3 && !decoder.nonstandard_sampling,
        "JPEG-LS RGB requires three full-resolution components"
    );
    ensure!(
        !decoder.color_transform,
        "JPEG-LS RGB color transform is unsupported"
    );
    ensure!(
        (2..=16).contains(&decoder.bits_per_sample),
        "invalid JPEG-LS RGB precision"
    );
    let samples = checked_pixel_count(decoder.width * 3, decoder.height)
        .context("JPEG-LS RGB sample count")?;
    ensure!(samples != 0, "JPEG-LS RGB dimensions must be nonzero");
    let mut output = vec![0.0; samples];
    let mut seen = [false; 3];
    let mode = decoder.interleave_mode;

    loop {
        ensure!(
            decoder.interleave_mode == mode,
            "JPEG-LS RGB scans disagree on interleave mode"
        );
        ensure!(
            decoder.point_transform == 0,
            "unsupported JPEG-LS RGB point transform"
        );
        ensure!(
            !lossless || decoder.near == 0,
            "DICOM JPEG-LS Lossless requires NEAR=0"
        );
        ensure!(
            decoder.near <= maximum_near_for_precision(decoder.bits_per_sample),
            "JPEG-LS RGB NEAR exceeds the precision-dependent limit"
        );
        let first_marker = data
            .windows(2)
            .position(|bytes| bytes[0] == 0xff && bytes[1] >= 0x80)
            .context("JPEG-LS RGB scan has no terminating marker")?;
        let (entropy, marker) = data.split_at(first_marker);
        let count = if mode == InterleaveMode::None { 1 } else { 3 };
        ensure!(
            decoder.scan_ids.len() == count,
            "incorrect JPEG-LS RGB scan component count"
        );
        let mut channels = [0; 3];
        for (channel, id) in channels.iter_mut().zip(&decoder.scan_ids) {
            let mut matches = decoder
                .components
                .iter()
                .enumerate()
                .filter(|(_, sof)| sof.id == *id);
            let (index, _) = matches
                .next()
                .context("unknown JPEG-LS RGB component identifier")?;
            ensure!(
                matches.next().is_none() && !seen[index],
                "duplicate JPEG-LS RGB component identifier"
            );
            *channel = index;
            seen[index] = true;
        }
        decode_entropy(decoder, entropy, &channels, &mut output, layout)?;
        let marker = next_rgb_marker(decoder, marker)?;
        ensure!(
            !decoder.color_transform,
            "JPEG-LS RGB color transform is unsupported"
        );
        if seen == [true; 3] {
            ensure!(
                matches!(marker, [0xff, 0xd9] | [0xff, 0xd9, 0]),
                "expected JPEG-LS RGB EOI"
            );
            return Ok(output);
        }
        let scan_start = parse_sos(decoder, marker, 0)?;
        data = &marker[scan_start..];
    }
}

fn decode_entropy(
    decoder: &JpegLsDecoder,
    entropy: &[u8],
    channels: &[usize; 3],
    output: &mut [f32],
    layout: PixelLayout,
) -> Result<()> {
    let mut reader = BitReader::new(entropy);
    let params = decoder.scan_params();
    let mut scan = Scan::new(&params)?;
    let cols = decoder.width;
    let rescale = |value| {
        let code = u16::try_from(value)
            .expect("reconstruction clamps to the validated JPEG-LS sample range");
        f32::from(code) * layout.rescale_slope + layout.rescale_intercept
    };
    match decoder.interleave_mode {
        InterleaveMode::SampleInterleaved => {
            let mut rows: [ReconstructionRows; 3] =
                std::array::from_fn(|_| ReconstructionRows::new(cols));
            for row in output.chunks_exact_mut(cols * 3).enumerate() {
                let (y, samples) = row;
                scan.row(&mut reader, &mut rows, y, |rgb| {
                    for (x, pixel) in samples.chunks_exact_mut(3).enumerate() {
                        for (&channel, component) in channels.iter().zip(rgb) {
                            pixel[channel] = rescale(component[x]);
                        }
                    }
                })?;
            }
        }
        InterleaveMode::None | InterleaveMode::LineInterleaved => {
            let count = decoder.scan_ids.len();
            let mut rows: [[ReconstructionRows; 1]; 3] =
                std::array::from_fn(|_| [ReconstructionRows::new(cols)]);
            let mut indices = [0; 3];
            for (y, samples) in output.chunks_exact_mut(cols * 3).enumerate() {
                for c in 0..count {
                    scan.swap_run_index(&mut indices[c]);
                    scan.row(&mut reader, &mut rows[c], y, |[row]| {
                        for (pixel, &value) in samples.chunks_exact_mut(3).zip(row) {
                            pixel[channels[c]] = rescale(value);
                        }
                    })?;
                    scan.swap_run_index(&mut indices[c]);
                    ensure!(
                        reader.valid(),
                        "invalid or truncated JPEG-LS RGB entropy data"
                    );
                }
            }
        }
    }
    if !reader.valid_padding() {
        bail!("invalid JPEG-LS RGB scan termination or padding");
    }
    Ok(())
}
