//! Preserve the supported public 0.6 seeded entry point through 0.7.
#![allow(
    deprecated,
    reason = "This consumer deliberately exercises the API scheduled for removal in 0.8"
)]

use coeus_autograd::Var;
use coeus_autograd::{mul as vmul, sum};
use coeus_core::SequentialBackend;
use coeus_nn::module::Module;
use coeus_tensor::Tensor;
use ritk_model::ssmmorph::state_space::native::{SelectiveStateSpace, SelectiveStateSpaceConfig};

type Bk = SequentialBackend;

fn ramp(shape: &[usize]) -> Vec<f32> {
    let n: usize = shape.iter().product();
    (0..n).map(|i| ((i % 17) as f32) / 17.0 - 0.5).collect()
}

fn var(shape: &[usize], data: &[f32], grad: bool) -> Var<f32, Bk> {
    Var::new(
        Tensor::from_slice_on(shape, data, &SequentialBackend).expect("test tensor is valid"),
        grad,
    )
    .expect("test tensor is valid")
}

/// Reduce `y` against a fixed pseudo-random linear functional `Σ wᵢ yᵢ`, a
/// well-conditioned oracle (a bare sum is nearly flat in the input because
/// the projection column sums cancel, so its central difference is
/// dominated by f32 round-off).
fn functional(y: &Var<f32, Bk>) -> Var<f32, Bk> {
    let shape = y.tensor.shape();
    let n: usize = shape.iter().product();
    let w: Vec<f32> = (0..n)
        .map(|i| (((i.wrapping_mul(2_654_435_761)) % 1000) as f32) / 1000.0 - 0.5)
        .collect();
    sum(&vmul(y, &var(shape, &w, false)).expect("test reduction succeeds"))
        .expect("test reduction succeeds")
}

fn small_ssm() -> SelectiveStateSpace<Bk> {
    let config = SelectiveStateSpaceConfig {
        input_dim: 4,
        output_dim: 4,
        state_dim: 3,
        expand_factor: 2,
        dt_rank: 3,
    };
    config.init()
}

#[test]
fn forward_shapes_and_finite() {
    let ssm = small_ssm();
    let shape = [2usize, 5, 4];
    let out = ssm
        .forward(&var(&shape, &ramp(&shape), false))
        .expect("module forward succeeds on the test input");
    assert_eq!(out.tensor.shape(), &[2, 5, 4]);
    let data = out.tensor.as_slice();
    assert!(data.iter().all(|v| v.is_finite()), "output must be finite");
    assert!(
        data.iter().any(|&v| v.abs() > 1e-6),
        "output must not be trivially zero"
    );
}

#[test]
fn forward_3d_shapes() {
    let ssm = small_ssm();
    let shape = [1usize, 4, 2, 3, 3];
    let out = ssm
        .forward_3d(&var(&shape, &ramp(&shape), false))
        .expect("module forward succeeds on the test input");
    assert_eq!(out.tensor.shape(), &[1, 4, 2, 3, 3]);
    assert!(out.tensor.as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn named_parameters_unique_and_complete() {
    let ssm = small_ssm();
    let named = ssm.named_parameters();
    assert_eq!(named.len(), ssm.parameters().len());
    let names: std::collections::HashSet<_> = named.iter().map(|p| p.name.clone()).collect();
    assert_eq!(names.len(), named.len(), "parameter paths must be unique");
    assert!(names.contains("in_proj.weight"));
    assert!(names.contains("out_proj.bias"));
    assert!(names.contains("a_log"));
    assert!(names.contains("d"));
}

/// Central-difference gradient check of `d(functional(forward(x)))/dx`
/// against autograd. Central differences are `O(h²)`-accurate; the bound
/// `tol_factor·(1+|g|)` covers truncation plus f32 rounding. A non-vacuity
/// guard rejects an all-zero probed gradient. `seq = 5` and `state = 3`
/// give the scan and state axes extent > 1 so the recurrence is exercised.
fn assert_fd_matches<F>(shape: &[usize], base: &[f32], probes: &[usize], forward: F)
where
    F: Fn(&Var<f32, Bk>) -> Var<f32, Bk>,
{
    let h = 1.0f32 / 128.0;
    let tol_factor = 3e-2f32;
    let input = var(shape, base, true);
    let loss = functional(&forward(&input));
    loss.backward()
        .expect("backward succeeds over the test loss");
    let grad = input.grad().expect("input gradient present");
    let grad = grad.as_slice();

    let mut max_analytic = 0.0f32;
    for &idx in probes {
        let mut plus = base.to_vec();
        let mut minus = base.to_vec();
        plus[idx] += h;
        minus[idx] -= h;
        let fp = functional(&forward(&var(shape, &plus, false)));
        let fm = functional(&forward(&var(shape, &minus, false)));
        let fd = (fp.tensor.as_slice()[0] - fm.tensor.as_slice()[0]) / (2.0 * h);
        let analytic = grad[idx];
        max_analytic = max_analytic.max(analytic.abs());
        let diff = (fd - analytic).abs();
        let tol = tol_factor * (1.0 + analytic.abs());
        assert!(
            diff <= tol,
            "grad mismatch at input[{idx}]: fd={fd}, autograd={analytic}, |Δ|={diff} > {tol}"
        );
    }
    assert!(
        max_analytic > 1e-6,
        "gradient check is vacuous — all probed gradients are ~0 ({max_analytic})"
    );
}

#[test]
fn selective_scan_block_gradient_matches_finite_difference() {
    // Exercises the full native forward/backward: input projection,
    // input-dependent Δ/B/C projections, discretization, the differentiable
    // selective scan along the length axis, C-projection reduction, the
    // SiLU-gated `D` skip connection, and the output projection.
    let ssm = small_ssm();
    let shape = [1usize, 5, 4];
    let base = ramp(&shape);
    assert_fd_matches(&shape, &base, &[0, 7, 13, 19], |x| {
        ssm.forward(x)
            .expect("module forward succeeds on the test input")
    });
}
