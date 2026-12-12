use super::*;
use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_nn::Module;
use coeus_tensor::Tensor;

#[test]
fn sequence_forward_is_finite_and_differentiable() {
    let layer =
        SelectiveStateSpace::<MoiraiBackend>::new(SelectiveStateSpaceConfig::new_with_dims(2, 2));
    let input = Var::new(
        Tensor::ones_on([1, 3, 2], &MoiraiBackend::new()).expect("test tensor is valid"),
        true,
    )
    .expect("test tensor is valid");

    let output = layer.forward(&input).expect("sequence shape is valid");

    assert_eq!(output.tensor.shape(), &[1, 3, 2]);
    assert!(output
        .tensor
        .as_slice()
        .iter()
        .all(|value| value.is_finite()));
    assert!(output.tensor.as_slice().iter().any(|&value| value != 0.0));
    output
        .backward()
        .expect("backward succeeds over the test loss");
    assert!(
        input.grad().is_some(),
        "selective scan must retain its input gradient"
    );
    assert!(layer
        .parameters()
        .iter()
        .all(|parameter| parameter.grad().is_some()));
}

#[test]
fn volumetric_forward_preserves_spatial_shape() {
    let layer =
        SelectiveStateSpace::<MoiraiBackend>::new(SelectiveStateSpaceConfig::new_with_dims(2, 3));
    let input = Var::new(
        Tensor::ones_on([1, 2, 2, 2, 2], &MoiraiBackend::new()).expect("test tensor is valid"),
        false,
    )
    .expect("test tensor is valid");

    let output = layer.forward_3d(&input).expect("volume shape is valid");

    assert_eq!(output.tensor.shape(), &[1, 3, 2, 2, 2]);
    assert!(output
        .tensor
        .as_slice()
        .iter()
        .all(|value| value.is_finite()));
}

/// Regression for #1241: with `C = 0` the scan term vanishes, and Mamba's
/// `selective_scan_ref` still passes the skip feed-through, so
/// `out = out_proj((D ⊙ x) ⊙ SiLU(z))` exactly.
#[test]
fn zero_output_matrix_leaves_mamba_skip_path() {
    let (input_dim, output_dim) = (2usize, 3usize);
    let config = SelectiveStateSpaceConfig::new_with_dims(input_dim, output_dim);
    let inner = input_dim * config.expand_factor;
    let mut layer = SelectiveStateSpace::<MoiraiBackend>::new(config);
    let mut parameters = layer.parameters();
    // Parameter order: input projection (weight, bias), output projection,
    // step contraction, step expansion, input matrix, output matrix (C), A, D.
    let backend = MoiraiBackend::new();
    let c_weight_shape = parameters[10].tensor.shape().to_vec();
    let c_bias_shape = parameters[11].tensor.shape().to_vec();
    parameters[10] = Var::new(
        Tensor::zeros_on(c_weight_shape, &backend).expect("zero tensor"),
        true,
    )
    .expect("zero tensor wraps");
    parameters[11] = Var::new(
        Tensor::zeros_on(c_bias_shape, &backend).expect("zero tensor"),
        true,
    )
    .expect("zero tensor wraps");
    // A non-trivial skip parameter D.
    let d_values: Vec<f32> = (0..inner).map(|i| 0.5 + i as f32 * 0.25).collect();
    parameters[13] = Var::new(
        Tensor::from_slice_on([inner], &d_values, &backend).expect("D tensor"),
        true,
    )
    .expect("D tensor wraps");
    layer.load_parameters(&parameters);

    let input_values = [0.3_f32, -0.7, 1.1, 0.2];
    let input = Var::new(
        Tensor::from_slice_on([1, 2, input_dim], &input_values, &backend).expect("input"),
        false,
    )
    .expect("input wraps");
    let output = layer.forward(&input).expect("sequence shape is valid");

    let in_w = parameters[0].tensor.as_slice().to_vec(); // [2·inner, input_dim]
    let in_b = parameters[1].tensor.as_slice().to_vec();
    let out_w = parameters[2].tensor.as_slice().to_vec(); // [output_dim, inner]
    let out_b = parameters[3].tensor.as_slice().to_vec();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let got = output.tensor.as_slice();
    for token in 0..2 {
        let x_in = &input_values[token * input_dim..(token + 1) * input_dim];
        let projected: Vec<f32> = (0..2 * inner)
            .map(|row| {
                in_b[row]
                    + (0..input_dim)
                        .map(|col| in_w[row * input_dim + col] * x_in[col])
                        .sum::<f32>()
            })
            .collect();
        let gated: Vec<f32> = (0..inner)
            .map(|i| d_values[i] * projected[i] * silu(projected[inner + i]))
            .collect();
        for o in 0..output_dim {
            let expected = out_b[o]
                + (0..inner)
                    .map(|i| out_w[o * inner + i] * gated[i])
                    .sum::<f32>();
            let actual = got[token * output_dim + o];
            assert!(
                (actual - expected).abs() < 1e-4,
                "token {token}, channel {o}: {actual} vs Mamba reference {expected}"
            );
        }
    }
}
