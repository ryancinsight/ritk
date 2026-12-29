//! Equivalence of the Coeus-backed scan with the Hillis-Steele scan it
//! replaced (#1485), plus a finite-difference gradient check of the live layer.

use super::scan::discretized_scan;
use super::{SelectiveStateSpace, SelectiveStateSpaceConfig};
use crate::ModelError;
use coeus_autograd::{add, cat, exp, mul, neg, reshape, slice, sum, sum_axis, Var};
use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use tyche_core::{Counter, Seed, SplitMix64, UserDomain};

type ScanTestDomain = UserDomain<{ u64::from_le_bytes(*b"rtkscnt1") }>;

type Bk = SequentialBackend;

/// The pre-#1485 production scan, kept verbatim as the reference: same
/// discretization, recurrence evaluated by a Hillis-Steele inclusive scan over
/// the affine maps `h ↦ Ā_t·h + u_t` built from `slice`/`mul`/`add`/`cat`.
fn reference_scan(
    state_dim: usize,
    a_log: &Var<f32, Bk>,
    x: &Var<f32, Bk>,
    dt: &Var<f32, Bk>,
    input_matrix: &Var<f32, Bk>,
    output_matrix: &Var<f32, Bk>,
) -> Result<Var<f32, Bk>, ModelError> {
    let shape = x.tensor.shape();
    let (batch, sequence, inner) = (shape[0], shape[1], shape[2]);
    let decay = exp(a_log).map_err(ModelError::backend)?;
    let neg_decay = neg(&decay).map_err(ModelError::backend)?;
    let state = reshape(&neg_decay, [inner, state_dim]).map_err(ModelError::backend)?;
    let dt_expanded = reshape(dt, [batch, sequence, inner, 1]).map_err(ModelError::backend)?;
    let state_expanded = reshape(&state, [1, 1, inner, state_dim]).map_err(ModelError::backend)?;
    let dt_state = mul(&dt_expanded, &state_expanded).map_err(ModelError::backend)?;
    let transition = exp(&dt_state).map_err(ModelError::backend)?;
    let input_expanded =
        reshape(input_matrix, [batch, sequence, 1, state_dim]).map_err(ModelError::backend)?;
    let discretized_input = mul(&dt_expanded, &input_expanded).map_err(ModelError::backend)?;
    let signal = reshape(x, [batch, sequence, inner, 1]).map_err(ModelError::backend)?;
    let forcing = mul(&discretized_input, &signal).map_err(ModelError::backend)?;
    let hidden = hillis_steele(transition, forcing)?;
    let output_expanded =
        reshape(output_matrix, [batch, sequence, 1, state_dim]).map_err(ModelError::backend)?;
    let projected = mul(&hidden, &output_expanded).map_err(ModelError::backend)?;
    let reduced = sum_axis(&projected, 3).map_err(ModelError::backend)?;
    reshape(&reduced, [batch, sequence, inner]).map_err(ModelError::backend)
}

/// Hillis-Steele scan for `h[t] = transition[t] * h[t-1] + forcing[t]`.
fn hillis_steele(
    mut transition: Var<f32, Bk>,
    mut forcing: Var<f32, Bk>,
) -> Result<Var<f32, Bk>, ModelError> {
    let shape = transition.tensor.shape();
    let (batch, sequence, inner, state) = (shape[0], shape[1], shape[2], shape[3]);
    let window = |from: usize, to: usize| [(0, batch), (from, to), (0, inner), (0, state)];
    let mut offset = 1;
    while offset < sequence {
        let current_transition =
            slice(&transition, &window(offset, sequence)).map_err(ModelError::backend)?;
        let current_forcing =
            slice(&forcing, &window(offset, sequence)).map_err(ModelError::backend)?;
        let previous_transition =
            slice(&transition, &window(0, sequence - offset)).map_err(ModelError::backend)?;
        let previous_forcing =
            slice(&forcing, &window(0, sequence - offset)).map_err(ModelError::backend)?;
        let next_transition =
            mul(&current_transition, &previous_transition).map_err(ModelError::backend)?;
        let carried = mul(&current_transition, &previous_forcing).map_err(ModelError::backend)?;
        let next_forcing = add(&carried, &current_forcing).map_err(ModelError::backend)?;
        let transition_prefix =
            slice(&transition, &window(0, offset)).map_err(ModelError::backend)?;
        let forcing_prefix = slice(&forcing, &window(0, offset)).map_err(ModelError::backend)?;
        transition =
            cat(&[&transition_prefix, &next_transition], 1).map_err(ModelError::backend)?;
        forcing = cat(&[&forcing_prefix, &next_forcing], 1).map_err(ModelError::backend)?;
        offset *= 2;
    }
    Ok(forcing)
}

/// SplitMix64 stream mapped to `[lo, hi)`.
struct Stream {
    seed: Seed,
    draw: u64,
}

impl Stream {
    fn new(seed: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            draw: 0,
        }
    }

    fn uniform(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let unit =
                    Counter::<ScanTestDomain, SplitMix64>::unit::<f32>(self.seed, 0, self.draw);
                self.draw = self.draw.wrapping_add(1);
                lo + (hi - lo) * unit
            })
            .collect()
    }
}

fn var(shape: &[usize], data: &[f32], grad: bool) -> Var<f32, Bk> {
    Var::new(
        Tensor::from_slice_on(shape, data, &SequentialBackend).expect("test tensor is valid"),
        grad,
    )
    .expect("test tensor is valid")
}

/// One random scan problem: `a_log`, `x`, `Δ`, `B`, `C` and a loss weight `w`.
struct Case {
    dims: [usize; 4],
    data: [Vec<f32>; 6],
}

impl Case {
    fn new(batch: usize, sequence: usize, inner: usize, state: usize, seed: u64) -> Self {
        let mut s = Stream::new(seed);
        let tokens = batch * sequence;
        Self {
            dims: [batch, sequence, inner, state],
            data: [
                // A = -exp(a_log) ∈ (-e, -1/e): decays from fast to slow.
                s.uniform(inner * state, -1.0, 1.0),
                s.uniform(tokens * inner, -1.0, 1.0),
                // Δ = softplus(·) > 0, typical range of the layer's step.
                s.uniform(tokens * inner, 0.01, 1.0),
                s.uniform(tokens * state, -1.0, 1.0),
                s.uniform(tokens * state, -1.0, 1.0),
                s.uniform(tokens * inner, -1.0, 1.0),
            ],
        }
    }

    /// Output `y` and the gradients of `Σ w ⊙ y` w.r.t. `a_log, x, Δ, B, C`.
    fn run<F>(&self, scan: F) -> (Vec<f32>, Vec<Vec<f32>>)
    where
        F: Fn(
            usize,
            &Var<f32, Bk>,
            &Var<f32, Bk>,
            &Var<f32, Bk>,
            &Var<f32, Bk>,
            &Var<f32, Bk>,
        ) -> Result<Var<f32, Bk>, ModelError>,
    {
        let [batch, sequence, inner, state] = self.dims;
        let token_inner = [batch, sequence, inner];
        let token_state = [batch, sequence, state];
        let inputs = [
            var(&[inner * state], &self.data[0], true),
            var(&token_inner, &self.data[1], true),
            var(&token_inner, &self.data[2], true),
            var(&token_state, &self.data[3], true),
            var(&token_state, &self.data[4], true),
        ];
        let [a_log, x, dt, b, c] = &inputs;
        let y = scan(state, a_log, x, dt, b, c).expect("scan succeeds on the test case");
        let weight = var(&token_inner, &self.data[5], false);
        let loss = sum(&mul(&y, &weight).expect("loss product")).expect("loss sum");
        loss.backward()
            .expect("backward succeeds over the test loss");
        let grads = inputs
            .iter()
            .map(|input| {
                input
                    .grad()
                    .expect("every scan input receives a gradient")
                    .as_slice()
                    .to_vec()
            })
            .collect();
        (y.tensor.as_slice().to_vec(), grads)
    }

    /// Sequential f64 evaluation of `y`, the accuracy oracle for both scans.
    fn exact(&self) -> Vec<f64> {
        let [batch, sequence, inner, state] = self.dims;
        let [a_log, x, dt, b, c, _] = &self.data;
        let mut y = vec![0.0f64; batch * sequence * inner];
        for bi in 0..batch {
            for i in 0..inner {
                let mut h = vec![0.0f64; state];
                for t in 0..sequence {
                    let token = bi * sequence + t;
                    let step = f64::from(dt[token * inner + i]);
                    let signal = f64::from(x[token * inner + i]);
                    let mut out = 0.0;
                    for (n, hn) in h.iter_mut().enumerate() {
                        let a = -f64::from(a_log[i * state + n]).exp();
                        let input = f64::from(b[token * state + n]);
                        *hn = (step * a).exp() * *hn + step * input * signal;
                        out += f64::from(c[token * state + n]) * *hn;
                    }
                    y[token * inner + i] = out;
                }
            }
        }
        y
    }
}

/// Largest elementwise difference relative to the reference's magnitude.
fn scaled_error(actual: &[f32], expected: &[f32]) -> f32 {
    let scale = expected.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let worst = actual
        .iter()
        .zip(expected)
        .fold(0.0f32, |m, (a, e)| m.max((a - e).abs()));
    worst / scale
}

/// Forward and reverse equivalence with the replaced Hillis-Steele scan on
/// random inputs at lengths 1 (no scan round), 2, 7 and 257 (non-powers of two)
/// and 64. Both are f32 evaluations of the same recurrence in a different
/// association order, so they agree to rounding: the bound 2e-6 relative to
/// the largest reference value (≈ 17 ulp; observed ≤ 2.3e-7) holds for the
/// outputs, for the gradients of `a_log`, `x`, `Δ`, `B` and `C`, and for the
/// outputs against a sequential f64 evaluation. The issue measured the same
/// agreement (`grad_a` within 3e-6) at L up to 16384.
#[test]
fn coeus_scan_matches_hillis_steele_forward_and_backward() {
    const TOLERANCE: f32 = 2e-6;
    let names = ["a_log", "x", "dt", "B", "C"];
    for (seed, sequence) in [1usize, 2, 7, 64, 257].into_iter().enumerate() {
        let case = Case::new(2, sequence, 3, 4, 0x1485 + seed as u64);
        let (y_new, grads_new) = case.run(discretized_scan);
        let (y_ref, grads_ref) = case.run(reference_scan);
        let error = scaled_error(&y_new, &y_ref);
        assert!(error <= TOLERANCE, "L={sequence}: forward error {error}");
        for ((name, new), reference) in names.iter().zip(&grads_new).zip(&grads_ref) {
            let error = scaled_error(new, reference);
            assert!(error <= TOLERANCE, "L={sequence}: ∂/∂{name} error {error}");
        }
        // Ā_0 never reaches an output (h_0 = B̄_0·x_0), so at L = 1 the
        // `a_log` gradient is exactly zero; every other gradient is non-trivial.
        let nontrivial = |g: &Vec<f32>| g.iter().any(|v| v.abs() > 1e-6);
        assert_eq!(
            nontrivial(&grads_new[0]),
            sequence > 1,
            "L={sequence}: ∂/∂a_log"
        );
        assert!(
            grads_new[1..].iter().all(nontrivial),
            "L={sequence}: every input gradient must be non-trivial"
        );

        let exact = case.exact();
        let exact_f32: Vec<f32> = exact.iter().map(|&v| v as f32).collect();
        let error = scaled_error(&y_new, &exact_f32);
        assert!(error <= TOLERANCE, "L={sequence}: error vs f64 {error}");
    }
}

/// Central-difference gradient check of the live layer's input gradient
/// through the Coeus scan, with `sequence = 5` and `state_dim = 3` so the
/// recurrence and state axes have extent > 1. A pseudo-random linear
/// functional replaces a bare sum, whose column sums nearly cancel.
#[test]
fn live_layer_gradient_matches_finite_difference() {
    let layer = SelectiveStateSpace::<Bk>::new(SelectiveStateSpaceConfig {
        state_dim: 3,
        dt_rank: 3,
        ..SelectiveStateSpaceConfig::new_with_dims(4, 4)
    });
    let shape = [1usize, 5, 4];
    let base = Stream::new(0x55_4D).uniform(20, -0.5, 0.5);
    let weight = Stream::new(0x57).uniform(20, -0.5, 0.5);
    let functional = |input: &Var<f32, Bk>| {
        let y = layer.forward(input).expect("layer forward succeeds");
        sum(&mul(&y, &var(&shape, &weight, false)).expect("product")).expect("sum")
    };
    let input = var(&shape, &base, true);
    functional(&input).backward().expect("backward succeeds");
    let grad = input.grad().expect("input gradient present");
    let grad = grad.as_slice();

    let h = 1.0f32 / 128.0;
    let mut largest = 0.0f32;
    for idx in [0usize, 7, 13, 19] {
        let (mut plus, mut minus) = (base.clone(), base.clone());
        plus[idx] += h;
        minus[idx] -= h;
        let fp = functional(&var(&shape, &plus, false)).tensor.as_slice()[0];
        let fm = functional(&var(&shape, &minus, false)).tensor.as_slice()[0];
        let fd = (fp - fm) / (2.0 * h);
        largest = largest.max(grad[idx].abs());
        let tolerance = 3e-2 * (1.0 + grad[idx].abs());
        assert!(
            (fd - grad[idx]).abs() <= tolerance,
            "input[{idx}]: finite difference {fd}, autograd {}",
            grad[idx]
        );
    }
    assert!(largest > 1e-6, "probed gradients are all ~0 ({largest})");
}
