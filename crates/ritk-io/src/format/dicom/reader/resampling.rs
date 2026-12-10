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

/// Source indices into the ordered acquired planes for one reconstructed plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceSource {
    /// The plane is at the position of this acquired source.
    Acquired(usize),
    /// Samples were blended from these two neighbouring source planes.
    Interpolated { lower: usize, upper: usize },
    /// Samples were copied from this source at another position.
    Copied(usize),
}

impl SliceSource {
    /// Classify the reconstruction independently of source numbering.
    pub const fn provenance(self) -> SliceProvenance {
        match self {
            Self::Acquired(_) => SliceProvenance::Acquired,
            Self::Interpolated { .. } => SliceProvenance::Interpolated,
            Self::Copied(_) => SliceProvenance::Copied,
        }
    }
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
    mut record: impl FnMut(SliceSource),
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
        for index in 0..src_positions.len() {
            record(SliceSource::Acquired(index));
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
        // Allow only roundoff in constructing the uniform target coordinate.
        // Cap the tolerance well below the minimum admitted plane separation.
        let roundoff = (4.0
            * f64::EPSILON
            * first
                .abs()
                .max((target_pos - first).abs())
                .max(target_pos.abs()))
        .min(1e-8);
        let acquired = [idx.checked_sub(1), Some(idx)]
            .into_iter()
            .flatten()
            .find(|&i| {
                src_positions
                    .get(i)
                    .is_some_and(|&p| (target_pos - p).abs() <= roundoff)
            });
        if let Some(i) = acquired {
            dest.copy_from_slice(frame_at(i));
            record(SliceSource::Acquired(i));
        } else if idx == 0 || idx == src_positions.len() {
            let nearest = idx.saturating_sub(1);
            dest.copy_from_slice(frame_at(nearest));
            record(SliceSource::Copied(nearest));
        } else {
            let lower = idx - 1;
            let upper = idx;
            let gap = src_positions[upper] - src_positions[lower];
            record(SliceSource::Interpolated { lower, upper });
            let t = ((target_pos - src_positions[lower]) / gap) as f32;
            let one_minus_t = 1.0_f32 - t;
            for ((d, &a), &b) in dest.iter_mut().zip(frame_at(lower)).zip(frame_at(upper)) {
                *d = one_minus_t * a + t * b;
            }
        }
    }
    output
}
