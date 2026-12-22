//! Initial scalar display interval. Sample only on volume admission.
//! File follow, explicit presets and manual edits never repeat this scan.

use super::{file_window_for_plane, FileWindow, GrayscalePresentation, VoiLutFunction};
use crate::{dicom::HangingProtocolDecision, LoadedVolume};
use ritk_io::format::dicom::DicomValueUnit;

pub(crate) fn opening_window(
    volume: &LoadedVolume,
    axis: usize,
    plane: usize,
    protocol: HangingProtocolDecision,
) -> FileWindow {
    if let Some(authored) = file_window_for_plane(volume, axis, plane) {
        return authored;
    }
    let preset = FileWindow::try_new(protocol.window_center, protocol.window_width)
        .expect("hanging protocols have finite centers and width at least one");
    if volume.channels != 1
        || volume.shape.contains(&0)
        || volume
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            != Some(volume.data.len())
    {
        return preset;
    }
    // Invalid presentation metadata is still rejected by the renderer.
    let Ok(presentation) = GrayscalePresentation::for_volume(volume) else {
        return preset;
    };
    let presentation = presentation.for_plane(volume, axis, plane);
    let Some((low, high)) = support(volume, axis, plane) else {
        return preset;
    };

    // Keep a CT protocol only where it displays contrast (or a visible
    // constant) and no explicit non-HU unit contradicts that choice.
    if volume
        .modality
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("CT"))
        && volume.metadata.as_ref().is_none_or(|meta| {
            meta.slices.iter().all(|s| {
                matches!(
                    s.value_unit,
                    DicomValueUnit::Unspecified | DicomValueUnit::Hounsfield
                )
            })
        })
    {
        let [a, b] = [low, high].map(|v| presentation.apply(preset.window_level(), f64::from(v)));
        if a != b || (low == high && (1..255).contains(&a)) {
            return preset;
        }
    }
    // Saturate only spans wider than the display width type can represent.
    // Midpoint avoids overflowing a same-sign sum. A constant gets the
    // largest continuous subunit interval so it maps exactly to mid-gray.
    let span = (high - low).min(f32::MAX);
    let center = low.midpoint(high);
    let (center, width) = if span == 0.0 {
        (low, 1.0_f32.next_down())
    } else if presentation.voi_function == VoiLutFunction::Linear && span >= 1.0 {
        // PS3.3 C.11.2.1.2 maps the endpoints c-0.5 ± (w-1)/2.
        (center + 0.5, span + 1.0)
    } else {
        (center, span)
    };
    FileWindow::try_display(center, width).expect("finite endpoints and positive bounded span")
}

/// Trim floor(N/200) observations from each tail (0.5% per side).
/// A tied central interval must not erase a sparse signal. Use the full
/// finite range in that case and when fewer than 200 values are present.
fn support(volume: &LoadedVolume, axis: usize, plane: usize) -> Option<(f32, f32)> {
    let mut count = 0;
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    visit(volume, axis, plane, |value| {
        count += 1;
        low = low.min(value);
        high = high.max(value);
    });
    if count == 0 {
        return None;
    }
    let trim = count / 200;
    if trim == 0 || low == high {
        return Some((low, high));
    }
    let [a, b] = ranks(volume, axis, plane, [trim, count - 1 - trim]);
    Some(if a < b { (a, b) } else { (low, high) })
}

fn visit(volume: &LoadedVolume, axis: usize, plane: usize, mut sample: impl FnMut(f32)) {
    volume.visit_slice_offsets(axis, plane, |index| {
        let value = volume.data[index];
        if value.is_finite() && volume.padding.is_padding(index) != Some(true) {
            sample(value);
        }
    });
}

const SIGN: u32 = 1 << 31;

/// Exact order statistics with two 256-counter histograms, independent
/// of the plane size. Negatives sort by reversed magnitude, nonnegatives
/// by increasing magnitude above the sign boundary. Select the next byte
/// of both ranks on each scan. Subtracting skipped counts leaves a rank
/// in the chosen prefix. Four selections identify the stored values exactly.
fn ranks(volume: &LoadedVolume, axis: usize, plane: usize, mut rank: [usize; 2]) -> [f32; 2] {
    let mut prefixes = [0u32; 2];
    let mut mask = 0u32;
    for byte in 0..4 {
        let mut counts = [[0usize; 256]; 2];
        visit(volume, axis, plane, |value| {
            let bits = value.to_bits();
            let key = if bits & SIGN == 0 { bits ^ SIGN } else { !bits };
            let bin = usize::from(key.to_be_bytes()[byte]);
            for (i, &prefix) in prefixes.iter().enumerate() {
                if key & mask == prefix {
                    counts[i][bin] += 1;
                }
            }
        });
        for (i, prefix) in prefixes.iter_mut().enumerate() {
            for bin in u8::MIN..=u8::MAX {
                let n = counts[i][usize::from(bin)];
                if rank[i] < n {
                    *prefix |= u32::from(bin) << (8 * (3 - byte));
                    break;
                }
                rank[i] -= n;
            }
        }
        mask = (mask >> 8) | 0xff00_0000;
    }
    prefixes.map(|key| f32::from_bits(if key & SIGN == 0 { !key } else { key ^ SIGN }))
}
