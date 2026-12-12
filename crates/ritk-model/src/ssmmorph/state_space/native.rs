//! Selective State Space (S6) module, Coeus-native.
//!
//! Coeus-native reimplementation of the Mamba/S6 selective state space block
//! (`SelectiveStateSpace`, still Coeus-typed for the
//! registration consumer). Input-dependent parameters `Δ`, `B`, `C` are
//! projected from the input; the discrete-time linear recurrence
//! `h_t = Ä€_t ⊙ h_{t-1} + BÌ„_t·x_t` is evaluated by the differentiable
//! [`coeus_autograd::selective_scan`] primitive, with the discretization
//! `Ä€ = exp(Δ·A)`, `BÌ„ = Δ·B` and the output projection `y_t = (C_t ⊙ h_t)`
//! summed over the state axis composing around it from element-wise autograd
//! ops. As in Mamba's `selective_scan_ref`, the skip parameter `D` adds a direct
//! feed-through `y_t + D ⊙ x_t`, which is then gated by `SiLU(z_t)` before the
//! output projection. Mamba's causal depthwise conv1d on `x` is not included.
//! Gradients flow to every projection weight, to `A` (via `a_log`), and to
//! the skip parameter `D`.
//!
//! Built on [`coeus_nn`]/[`coeus_autograd`] over [`coeus_autograd::Var`]; no
//! Coeus tensors, modules, or backends cross this boundary. Concrete `f32`,
//! matching the [`coeus_autograd::selective_scan`]/interpolation subsystem.

use crate::error::ModelError;
use coeus_autograd::{
    add, exp, mul, neg, permute, reshape, selective_scan, silu, slice, softplus, sum_axis,
    unsqueeze, Parameter, Var,
};
use coeus_core::{Backend, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_nn::module::Module;
use coeus_nn::Linear;
use coeus_ops::{BackendOps, CpuBackend};
use coeus_tensor::Tensor;

/// Base seed for deterministic Kaiming initialization; the odd increment
/// (golden-ratio constant) decorrelates successive projections' weight draws.
const INIT_SEED: u64 = 0x5342_4D53; // "SSMS"
/// Golden-ratio odd increment for per-layer seed advancement.
const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Configuration for [`SelectiveStateSpace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectiveStateSpaceConfig {
    /// Input channel dimension.
    pub input_dim: usize,
    /// Output channel dimension (typically `input_dim * expand_factor`).
    pub output_dim: usize,
    /// State dimension `N` of the SSM.
    pub state_dim: usize,
    /// Expansion factor for the inner (hidden) dimension.
    pub expand_factor: usize,
    /// Rank for the low-rank `Δ` parameterization.
    pub dt_rank: usize,
}

impl SelectiveStateSpaceConfig {
    /// Configuration with `input_dim`/`output_dim` and the paper defaults
    /// (`state_dim = 16`, `expand_factor = 2`, `dt_rank = 16`).
    #[must_use]
    pub fn new_with_dims(input_dim: usize, output_dim: usize) -> Self {
        Self {
            input_dim,
            output_dim,
            state_dim: 16,
            expand_factor: 2,
            dt_rank: 16,
        }
    }

    /// Instantiate a [`SelectiveStateSpace`] over backend `B`.
    #[must_use]
    pub fn init<B>(&self) -> SelectiveStateSpace<B>
    where
        B: Backend + BackendOps<f32> + Default + CpuBackend,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
    {
        SelectiveStateSpace::new(self, INIT_SEED)
    }
}

/// Selective State Space (S6) block.
///
/// `forward` maps a `[batch, seq, input_dim]` sequence to
/// `[batch, seq, output_dim]`; [`SelectiveStateSpace::forward_3d`] adapts a
/// `[batch, channels, D, H, W]` volume by flattening the spatial axes into the
/// sequence axis.
#[derive(Clone)]
pub struct SelectiveStateSpace<B: Backend + BackendOps<f32> + Default> {
    in_proj: Linear<f32, B>,
    out_proj: Linear<f32, B>,
    dt_in_proj: Linear<f32, B>,
    dt_proj: Linear<f32, B>,
    b_proj: Linear<f32, B>,
    c_proj: Linear<f32, B>,
    /// Log-parameterized state matrix `A = -exp(a_log)`, flattened
    /// `[inner_dim * state_dim]`.
    a_log: Var<f32, B>,
    /// Skip-connection gain `D`, `[inner_dim]`.
    d: Var<f32, B>,
    input_dim: usize,
    output_dim: usize,
    state_dim: usize,
    expand_factor: usize,
}

impl<B> SelectiveStateSpace<B>
where
    B: Backend + BackendOps<f32> + Default + CpuBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    /// Construct with Kaiming-uniform projection weights (fan-in scaled, the
    /// scheme the original Coeus model relied on), zero biases, HiPPO-real
    /// `a_log` initialization (`A[n] = -(n+1)`, i.e. `a_log[n] = ln(n+1)`), and
    /// `D = 1`. `seed` seeds the deterministic weight draws.
    ///
    /// # Panics
    /// Panics when a configured dim is zero: configs this crate builds
    /// carry positive dims.
    #[must_use]
    pub fn new(config: &SelectiveStateSpaceConfig, seed: u64) -> Self {
        let backend = B::default();
        let inner_dim = config.input_dim * config.expand_factor;

        let mut current = seed;
        // Each projection used to be built and then re-initialized, because
        // `Linear::new` left every weight at 1.0 (coeus ADR 0067). `with_seed`
        // draws them directly and keeps the same per-projection seed walk.
        let mut make_linear = |in_features: usize, out_features: usize| {
            current = current.wrapping_add(SEED_STEP);
            Linear::<f32, B>::with_seed(in_features, out_features, true, current)
                .expect("invariant: SSM projection fan is positive")
        };

        let in_proj = make_linear(config.input_dim, inner_dim * 2);
        let out_proj = make_linear(inner_dim, config.output_dim);
        let dt_in_proj = make_linear(inner_dim, config.dt_rank);
        let dt_proj = make_linear(config.dt_rank, inner_dim);
        let b_proj = make_linear(inner_dim, config.state_dim);
        let c_proj = make_linear(inner_dim, config.state_dim);

        // HiPPO-real A: A[i] = -(n+1), n = i mod state_dim, stored as its log.
        let a_init: Vec<f32> = (0..inner_dim * config.state_dim)
            .map(|i| ((i % config.state_dim) as f32 + 1.0).ln())
            .collect();
        let a_tensor = Tensor::from_slice_on([inner_dim * config.state_dim], &a_init, &backend)
            .expect("invariant: HiPPO init values match their shape");
        let a_log = Var::new(a_tensor, true).expect("invariant: a-log wraps its tensor");
        let d = Var::new(
            Tensor::ones_on([inner_dim], &backend).expect("invariant: skip shape is valid"),
            true,
        )
        .expect("invariant: skip wraps its tensor");

        Self {
            in_proj,
            out_proj,
            dt_in_proj,
            dt_proj,
            b_proj,
            c_proj,
            a_log,
            d,
            input_dim: config.input_dim,
            output_dim: config.output_dim,
            state_dim: config.state_dim,
            expand_factor: config.expand_factor,
        }
    }
}

impl<B> SelectiveStateSpace<B>
where
    B: Backend + BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    /// Selective-scan forward for a `[batch, seq, input_dim]` sequence.
    ///
    /// # Panics
    /// If `input` is not rank-3 or its last axis is not `input_dim`.
    ///
    /// # Errors
    /// Propagates module failures from the projection layers.
    pub fn forward(&self, input: &Var<f32, B>) -> Result<Var<f32, B>, ModelError> {
        let sh = input.tensor.shape();
        assert_eq!(sh.len(), 3, "SelectiveStateSpace: input must be rank-3");
        assert_eq!(
            sh[2], self.input_dim,
            "SelectiveStateSpace: input last axis must equal input_dim"
        );
        let (batch, seq) = (sh[0], sh[1]);
        let inner = self.input_dim * self.expand_factor;

        // Input projection, split into the SSM branch `x` and the gating
        // residual (channels `[0, inner)` and `[inner, 2·inner)`).
        let proj = self.in_proj.forward(input)?;
        let x = slice(&proj, &[(0, batch), (0, seq), (0, inner)]).map_err(ModelError::backend)?;
        let residual = slice(&proj, &[(0, batch), (0, seq), (inner, inner * 2)])
            .map_err(ModelError::backend)?;

        // Input-dependent Δ: low-rank projection then softplus (Δ > 0).
        let dt_low = self.dt_in_proj.forward(&x)?;
        let dt_high = self.dt_proj.forward(&dt_low)?;
        let dt = softplus(&dt_high).map_err(ModelError::backend)?;
        let b = self.b_proj.forward(&x)?; // [batch, seq, state]
        let c = self.c_proj.forward(&x)?; // [batch, seq, state]

        // A = -exp(a_log) reshaped to [inner, state].
        let a_exp = exp(&self.a_log).map_err(ModelError::backend)?;
        let a_neg = neg(&a_exp).map_err(ModelError::backend)?;
        let a = reshape(&a_neg, [inner, self.state_dim]).map_err(ModelError::backend)?;

        // Discretize and assemble the scan inputs, all broadcast to
        // [batch, seq, inner, state] so `selective_scan` sees matched shapes.
        let dt_exp = unsqueeze(&dt, 3).map_err(ModelError::backend)?; // [batch, seq, inner, 1]
        let a_3d = unsqueeze(&a, 0).map_err(ModelError::backend)?;
        let a_exp = unsqueeze(&a_3d, 0).map_err(ModelError::backend)?; // [1, 1, inner, state]
        let dt_a = mul(&dt_exp, &a_exp).map_err(ModelError::backend)?;
        let a_bar = exp(&dt_a).map_err(ModelError::backend)?; // Ä€ = exp(Δ·A)

        let b_exp = unsqueeze(&b, 2).map_err(ModelError::backend)?; // [batch, seq, 1, state]
        let b_bar = mul(&dt_exp, &b_exp).map_err(ModelError::backend)?; // BÌ„ = Δ·B
        let x_exp = unsqueeze(&x, 3).map_err(ModelError::backend)?; // [batch, seq, inner, 1]
        let u = mul(&b_bar, &x_exp).map_err(ModelError::backend)?; // U = BÌ„·x

        // h_t = Ä€_t ⊙ h_{t-1} + U_t along the sequence axis.
        let h = selective_scan(&a_bar, &u).map_err(ModelError::backend)?; // [batch, seq, inner, state]

        // y = (C ⊙ h).sum(state). `sum_axis` keeps the reduced axis, so drop it.
        let c_exp = unsqueeze(&c, 2).map_err(ModelError::backend)?; // [batch, seq, 1, state]
        let hc = mul(&h, &c_exp).map_err(ModelError::backend)?;
        let summed = sum_axis(&hc, 3).map_err(ModelError::backend)?;
        let y = reshape(&summed, [batch, seq, inner]).map_err(ModelError::backend)?;

        // Mamba `selective_scan_ref`: skip feed-through `y + D ⊙ x`, then the
        // `SiLU(z)` gate (#1241).
        let d_2d = unsqueeze(&self.d, 0).map_err(ModelError::backend)?;
        let d_exp = unsqueeze(&d_2d, 0).map_err(ModelError::backend)?; // [1, 1, inner]
        let skip = mul(&x, &d_exp).map_err(ModelError::backend)?;
        let y_skip = add(&y, &skip).map_err(ModelError::backend)?;
        let gate = silu(&residual).map_err(ModelError::backend)?;
        let gated = mul(&y_skip, &gate).map_err(ModelError::backend)?;

        Ok(self.out_proj.forward(&gated)?)
    }

    /// Selective-scan forward for a `[batch, channels, D, H, W]` volume, with
    /// `channels == input_dim`. Spatial axes are flattened row-major into the
    /// sequence axis, scanned, and restored to `[batch, output_dim, D, H, W]`.
    /// # Errors
    /// Propagates module failures from the projection layers.
    pub fn forward_3d(&self, input: &Var<f32, B>) -> Result<Var<f32, B>, ModelError> {
        let sh = input.tensor.shape();
        assert_eq!(sh.len(), 5, "SelectiveStateSpace: forward_3d input rank-5");
        let (batch, channels) = (sh[0], sh[1]);
        let (dd, hh, ww) = (sh[2], sh[3], sh[4]);
        let seq = dd * hh * ww;

        let channels_last = permute(input, &[0, 2, 3, 4, 1]).map_err(ModelError::backend)?;
        let flat = reshape(&channels_last, [batch, seq, channels]).map_err(ModelError::backend)?;
        let out = self.forward(&flat)?; // [batch, seq, output_dim]
        let restored = permute(&out, &[0, 2, 1]).map_err(ModelError::backend)?; // [batch, output_dim, seq]
        reshape(&restored, [batch, self.output_dim, dd, hh, ww]).map_err(ModelError::backend)
    }
}

impl<B> Module<f32, B> for SelectiveStateSpace<B>
where
    B: Backend + BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn parameters(&self) -> Vec<Var<f32, B>> {
        let mut params = Vec::new();
        for layer in [
            &self.in_proj,
            &self.out_proj,
            &self.dt_in_proj,
            &self.dt_proj,
            &self.b_proj,
            &self.c_proj,
        ] {
            params.extend(layer.parameters());
        }
        params.push(self.a_log.clone());
        params.push(self.d.clone());
        params
    }

    fn named_parameters(&self) -> Vec<Parameter<f32, B>> {
        let mut named = Vec::new();
        for (prefix, layer) in [
            ("in_proj", &self.in_proj),
            ("out_proj", &self.out_proj),
            ("dt_in_proj", &self.dt_in_proj),
            ("dt_proj", &self.dt_proj),
            ("b_proj", &self.b_proj),
            ("c_proj", &self.c_proj),
        ] {
            named.extend(
                layer
                    .named_parameters()
                    .into_iter()
                    .map(|parameter| parameter.with_prefix(prefix)),
            );
        }
        named.push(Parameter::new(self.a_log.clone(), "a_log"));
        named.push(Parameter::new(self.d.clone(), "d"));
        named
    }

    fn forward(
        &self,
        input: &Var<f32, B>,
    ) -> Result<Var<f32, B>, coeus_nn::ModuleError<<B as coeus_core::ComputeBackend>::Error>> {
        Ok(SelectiveStateSpace::forward(self, input)
            .expect("invariant: module input satisfies selective state-space contract"))
    }

    fn load_parameters(&mut self, params: &[Var<f32, B>]) {
        let mut offset = 0;
        for layer in [
            &mut self.in_proj,
            &mut self.out_proj,
            &mut self.dt_in_proj,
            &mut self.dt_proj,
            &mut self.b_proj,
            &mut self.c_proj,
        ] {
            let count = layer.parameters().len();
            layer.load_parameters(&params[offset..offset + count]);
            offset += count;
        }
        self.a_log = params[offset].clone();
        self.d = params[offset + 1].clone();
    }
}
