//! Numerical constraint evaluation bounding configurations for optimization solvers.

use super::config::{NumericalCheck, ValidationConfig};
use crate::error::{RegistrationError, Result};
use coeus_core::CpuAddressableStorage;
use ritk_image::tensor::{Backend, Tensor};

/// Validate a tensor's values against `config`.
///
/// With [`NumericalCheck::Enabled`], any NaN or ±Inf element is rejected,
/// whatever the value bounds are; then each configured bound (`min_value`,
/// `max_value`) is applied on its own.
pub fn validate_tensor<B: Backend>(tensor: &Tensor<f32, B>, config: &ValidationConfig) -> Result<()>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    if config.numerical_check == NumericalCheck::Disabled {
        return Ok(());
    }

    let values = tensor.as_slice();
    // `f32::min`/`f32::max` return the non-NaN operand, so a min/max fold
    // silently drops NaN; test finiteness explicitly first (#1209).
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        return Err(RegistrationError::numerical_instability(format!(
            "Tensor contains a non-finite value {value} at flat index {index}"
        )));
    }

    if config.min_value.is_none() && config.max_value.is_none() {
        return Ok(());
    }
    let min_val = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max_val = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let below = config.min_value.is_some_and(|min| min_val < min);
    let above = config.max_value.is_some_and(|max| max_val > max);
    if below || above {
        let bound = |b: Option<f32>| b.map_or_else(|| "unbounded".to_owned(), |b| b.to_string());
        return Err(RegistrationError::numerical_instability(format!(
            "Tensor values out of bounds: [{:.6}, {:.6}] vs expected [{}, {}]",
            min_val,
            max_val,
            bound(config.min_value),
            bound(config.max_value)
        )));
    }

    Ok(())
}

pub fn validate_learning_rate(lr: f64) -> Result<()> {
    if lr <= 0.0 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Learning rate must be positive, got {}",
            lr
        )));
    }
    if lr > 10.0 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Learning rate too large: {}",
            lr
        )));
    }
    if lr < 1e-10 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Learning rate too small: {}",
            lr
        )));
    }
    Ok(())
}

pub fn validate_iterations(iterations: usize) -> Result<()> {
    if iterations == 0 {
        return Err(RegistrationError::invalid_configuration(
            "Iterations must be positive",
        ));
    }
    if iterations > 1_000_000 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Iterations too large: {}",
            iterations
        )));
    }
    Ok(())
}

pub fn validate_histogram_params(
    num_bins: usize,
    min_intensity: f32,
    max_intensity: f32,
) -> Result<()> {
    if num_bins < 2 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Number of bins must be at least 2, got {}",
            num_bins
        )));
    }
    if num_bins > 1024 {
        return Err(RegistrationError::invalid_configuration(format!(
            "Number of bins too large: {}",
            num_bins
        )));
    }
    if min_intensity >= max_intensity {
        return Err(RegistrationError::invalid_configuration(format!(
            "min_intensity ({}) must be less than max_intensity ({})",
            min_intensity, max_intensity
        )));
    }
    Ok(())
}

pub fn validate_lbfgs_history_size(history_size: usize) -> Result<()> {
    if history_size < 1 {
        return Err(RegistrationError::invalid_configuration(
            "L-BFGS history size must be at least 1",
        ));
    }
    if history_size > 100 {
        return Err(RegistrationError::invalid_configuration(format!(
            "L-BFGS history size too large: {}",
            history_size
        )));
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests_numerical.rs"]
mod tests;
