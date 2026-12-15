//! Infer display order only between measured MR planes. Never synthesize source tags.
use super::super::super::{geometry::dot, types::DicomSliceMetadata};
use anyhow::{ensure, Context, Result};

/// An instance number by itself is not a coordinate. Require contiguous unique
/// numbers, measured endpoints, and a common step consistent with every IPP.
pub(super) fn recover(
    slices: &mut [DicomSliceMetadata],
    normal: Option<[f64; 3]>,
) -> Result<Option<f64>> {
    if slices.len() < 2
        || slices.iter().all(|s| s.image_position_patient.is_some())
        || slices.iter().all(|s| s.image_position_patient.is_none())
    {
        return Ok(None);
    }
    let n = normal.context("partial MR positions without orientation")?;
    slices.sort_by_key(|s| s.instance_number);
    ensure!(
        slices
            .iter()
            .all(|s| s.instance_number.is_some() && s.image_orientation_patient.is_some())
            && slices.windows(2).all(
                |w| w[0].instance_number.and_then(|i| i.checked_add(1)) == w[1].instance_number
            ),
        "partial MR positions require contiguous instance numbers"
    );
    let start = slices[0]
        .image_position_mm()
        .context("missing first MR position")?;
    let end = slices
        .last()
        .and_then(|s| s.image_position_mm())
        .context("missing last MR position")?;
    let step = (dot(end, n) - dot(start, n)) / (slices.len() - 1) as f64;
    ensure!(
        step.is_finite() && step.abs() > 1e-3,
        "ambiguous MR position step"
    );
    for (index, slice) in slices.iter().enumerate() {
        if let Some(pos) = slice.image_position_mm() {
            ensure!(
                (0..3).all(
                    |axis| (pos[axis] - start[axis] - n[axis] * step * index as f64).abs()
                        <= (step.abs() * 0.01).min(0.01)
                ),
                "MR positions disagree with instance order"
            );
        }
    }
    if step.is_sign_negative() {
        slices.reverse();
    }
    Ok(Some(step.abs()))
}
