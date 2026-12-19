//! `f64` → `f32` narrowing for NIfTI-1 header encoding and affine
//! derivation, with finiteness and range validation.

use anyhow::{bail, Result};

pub(super) fn f64_affine_to_f32(values: [[f64; 4]; 4]) -> Result<[[f32; 4]; 4]> {
    let mut out = [[0.0_f32; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            out[row][col] = checked_f64_to_f32(values[row][col], "affine")?;
        }
    }
    Ok(out)
}

/// Narrow a `f64` to `f32`, returning an error if non-finite or out of range.
pub(super) fn checked_f64_to_f32(value: f64, field: &str) -> Result<f32> {
    if !value.is_finite() || value < f64::from(f32::MIN) || value > f64::from(f32::MAX) {
        bail!("NIfTI {field} value must be finite and f32-representable, got {value}");
    }
    Ok(value as f32)
}
