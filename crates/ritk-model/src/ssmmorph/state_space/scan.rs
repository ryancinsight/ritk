//! Discretized S6 selective scan.
//!
//! Discretizes the input-dependent parameters (`Ā = exp(Δ·A)`, `B̄ = Δ·B`,
//! Mamba's `selective_scan_ref`, Gu & Dao 2023, Alg. 2) and evaluates the
//! linear recurrence `h_t = Ā_t ⊙ h_{t-1} + B̄_t·x_t` with the differentiable
//! O(L) [`coeus_autograd::selective_scan`] primitive. That primitive replaced a
//! local Hillis-Steele scan whose ⌈log₂ L⌉ rounds built about `9·log₂ L`
//! full-size autograd nodes (#1485); the reference copy kept in the
//! `scan_tests` module pins forward and gradient equivalence.

use coeus_autograd::{exp, mul, neg, reshape, selective_scan, sum_axis, Var};

use crate::ModelError;
use coeus_core::{Backend, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_ops::BackendOps;

/// `y_t = Σ_n C_t[n]·h_t[:, n]` for `h_t = exp(Δ_t·A) ⊙ h_{t-1} + (Δ_t·B_t)·x_t`.
///
/// Shapes: `x`, `dt` are `[batch, sequence, inner]`; `input_matrix` (`B`) and
/// `output_matrix` (`C`) are `[batch, sequence, state_dim]`; `a_log` holds
/// `inner·state_dim` values with `A = -exp(a_log)`. Returns
/// `[batch, sequence, inner]`.
pub(crate) fn discretized_scan<B>(
    state_dim: usize,
    a_log: &Var<f32, B>,
    x: &Var<f32, B>,
    dt: &Var<f32, B>,
    input_matrix: &Var<f32, B>,
    output_matrix: &Var<f32, B>,
) -> Result<Var<f32, B>, ModelError>
where
    B: Backend + BackendOps<f32>,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let shape = x.tensor.shape();
    let (batch, sequence, inner) = (shape[0], shape[1], shape[2]);
    let decay = exp(a_log).map_err(ModelError::backend)?;
    let neg_decay = neg(&decay).map_err(ModelError::backend)?;
    let state = reshape(&neg_decay, [inner, state_dim]).map_err(ModelError::backend)?;
    let dt_expanded = reshape(dt, [batch, sequence, inner, 1]).map_err(ModelError::backend)?;
    let state_expanded = reshape(&state, [1, 1, inner, state_dim]).map_err(ModelError::backend)?;
    let dt_state = mul(&dt_expanded, &state_expanded).map_err(ModelError::backend)?;
    // Ā = exp(Δ·A), broadcast to [batch, sequence, inner, state].
    let transition = exp(&dt_state).map_err(ModelError::backend)?;
    let input_expanded =
        reshape(input_matrix, [batch, sequence, 1, state_dim]).map_err(ModelError::backend)?;
    let discretized_input = mul(&dt_expanded, &input_expanded).map_err(ModelError::backend)?;
    let signal = reshape(x, [batch, sequence, inner, 1]).map_err(ModelError::backend)?;
    // B̄·x, also [batch, sequence, inner, state]: the primitive requires both
    // operands to share one shape.
    let forcing = mul(&discretized_input, &signal).map_err(ModelError::backend)?;
    let hidden = selective_scan(&transition, &forcing).map_err(ModelError::backend)?;
    let output_expanded =
        reshape(output_matrix, [batch, sequence, 1, state_dim]).map_err(ModelError::backend)?;
    let projected = mul(&hidden, &output_expanded).map_err(ModelError::backend)?;
    let reduced = sum_axis(&projected, 3).map_err(ModelError::backend)?;
    reshape(&reduced, [batch, sequence, inner]).map_err(ModelError::backend)
}
