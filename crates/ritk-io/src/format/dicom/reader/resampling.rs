//! Spatial resampling and source-plane attribution.

/// Resample decoded frames from nonuniform source positions to a uniform grid.
///
/// `decoded_frames` is one contiguous, row-major buffer of `src_positions.len()`
/// fixed-length frames (`decoded_frames.len() == src_positions.len() * frame_len`),
/// never a per-frame allocation; the result is the same flat layout over the
/// resampled frame count.
///
/// # Mathematical specification
///
/// Given sorted source positions p[0..N] and decoded frames src[0..N] (each of
/// length `frame_len`):
/// - `N_target = round((p[N-1] - p[0]) / target_spacing) + 1`
/// - `target[k] = p[0] + k × target_spacing`, k ∈ [0, N_target)
///
/// For each target frame k, locate bracketing source pair (lo, hi) and interpolate:
///   `output[k][j] = (1 - t) × src[lo][j] + t × src[hi][j]`
///
/// Edge cases: clamp to first/last frame; degenerate gap uses frame lo.
pub(in crate::format::dicom) fn resampled_frame_count(
    src_positions: &[f64],
    target_spacing: f64,
) -> usize {
    if src_positions.is_empty() || target_spacing <= 0.0 || !target_spacing.is_finite() {
        return src_positions.len();
    }
    let first = src_positions[0];
    let Some(&last) = src_positions.last() else {
        return src_positions.len();
    };
    let span = last - first;
    if span <= 0.0 || !span.is_finite() {
        return src_positions.len();
    }
    ((span / target_spacing).round() as usize).saturating_add(1)
}

/// Origin of one output plane in a spatial reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SliceProvenance {
    /// Samples come from an acquired frame at this position.
    Acquired,
    /// Samples are linearly interpolated between two acquired frames.
    Interpolated,
    /// Samples are copied from a nearby frame at a different position.
    Copied,
}

pub(in crate::format::dicom) fn resample_frames_linear(
    decoded_frames: &[f32],
    frame_len: usize,
    src_positions: &[f64],
    target_spacing: f64,
) -> Vec<f32> {
    resample_frames_with_provenance(
        decoded_frames,
        frame_len,
        src_positions,
        target_spacing,
        |_| {},
    )
}

pub(in crate::format::dicom) fn resample_frames_with_provenance(
    decoded_frames: &[f32],
    frame_len: usize,
    src_positions: &[f64],
    target_spacing: f64,
    mut record: impl FnMut(SliceProvenance),
) -> Vec<f32> {
    debug_assert_eq!(
        decoded_frames.len(),
        frame_len.saturating_mul(src_positions.len())
    );
    let Some((&first, &last)) = src_positions.first().zip(src_positions.last()) else {
        return decoded_frames.to_vec();
    };
    let span = last - first;
    if target_spacing <= 0.0 || !target_spacing.is_finite() || span <= 0.0 || !span.is_finite() {
        for _ in src_positions {
            record(SliceProvenance::Acquired);
        }
        return decoded_frames.to_vec();
    }
    let n_target = resampled_frame_count(src_positions, target_spacing);
    let mut output = vec![0.0_f32; n_target * frame_len];
    let frame_at = |i: usize| &decoded_frames[i * frame_len..(i + 1) * frame_len];

    // Indexed slicing rather than `chunks_mut(frame_len)`: a degenerate
    // zero-length frame (`frame_len == 0`) makes every output frame empty,
    // which `chunks_mut` cannot express (it panics on a zero chunk size).
    for k in 0..n_target {
        let dest = &mut output[k * frame_len..(k + 1) * frame_len];
        let target_pos = first + k as f64 * target_spacing;
        let idx = src_positions.partition_point(|&p| p <= target_pos);
        if idx == 0 {
            dest.copy_from_slice(frame_at(0));
            record(SliceProvenance::Copied);
        } else if idx == src_positions.len() {
            dest.copy_from_slice(frame_at(idx - 1));
            record(if target_pos == last {
                SliceProvenance::Acquired
            } else {
                SliceProvenance::Copied
            });
        } else {
            let lo = idx - 1;
            let hi = idx;
            let gap = src_positions[hi] - src_positions[lo];
            if target_pos == src_positions[lo] {
                dest.copy_from_slice(frame_at(lo));
                record(SliceProvenance::Acquired);
            } else if gap < 1e-10 {
                dest.copy_from_slice(frame_at(lo));
                record(SliceProvenance::Copied);
            } else {
                record(SliceProvenance::Interpolated);
                let t = ((target_pos - src_positions[lo]) / gap) as f32;
                let one_minus_t = 1.0_f32 - t;
                for ((d, &a), &b) in dest.iter_mut().zip(frame_at(lo)).zip(frame_at(hi)) {
                    *d = one_minus_t * a + t * b;
                }
            }
        }
    }
    output
}
