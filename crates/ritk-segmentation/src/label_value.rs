//! Integer labels stored in `f32` voxels.
//!
//! `f32` holds every integer up to 2^24 (`2^f32::MANTISSA_DIGITS`) exactly and
//! skips odd integers past it, so a label image can carry labels
//! `0..=2^24` and a labelling filter at most 2^24 distinct labels. Every
//! filter that reads or writes labels in `f32` voxels takes the limit and the
//! check from here.

/// Largest label an `f32` voxel holds exactly: 2^24.
pub(crate) const MAX_EXACT_LABEL: u32 = 1 << f32::MANTISSA_DIGITS;

/// [`MAX_EXACT_LABEL`] as a count of labels or voxels.
pub(crate) const MAX_EXACT_LABELS: usize = MAX_EXACT_LABEL as usize;

/// Whether `value` is a label: a finite non-negative integer no larger than
/// 2^24.
pub(crate) fn is_label(value: f32) -> bool {
    value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= MAX_EXACT_LABEL as f32
}

/// The label a voxel value encodes, or an error for a value that is not one.
pub(crate) fn label_of(value: f32) -> anyhow::Result<u32> {
    anyhow::ensure!(
        is_label(value),
        "label values must be finite non-negative integers no larger than 2^24, got {value}"
    );
    Ok(value as u32)
}

/// The voxel value that encodes `label`, or an error past 2^24.
pub(crate) fn value_of(label: u32) -> anyhow::Result<f32> {
    anyhow::ensure!(
        label <= MAX_EXACT_LABEL,
        "label {label} is larger than 2^24 and cannot be written to an f32 image exactly"
    );
    Ok(label as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_the_integers_f32_holds_exactly() {
        assert_eq!(MAX_EXACT_LABEL as f32 + 1.0, MAX_EXACT_LABEL as f32);
        for value in [0.0, 1.0, 16_777_216.0] {
            assert!(is_label(value), "{value}");
        }
        for value in [-1.0, 1.5, 16_777_218.0, f32::NAN, f32::INFINITY] {
            assert!(!is_label(value), "{value}");
            assert!(label_of(value).is_err());
        }
        assert_eq!(value_of(MAX_EXACT_LABEL).ok(), Some(16_777_216.0));
        assert!(value_of(MAX_EXACT_LABEL + 1).is_err());
    }
}
