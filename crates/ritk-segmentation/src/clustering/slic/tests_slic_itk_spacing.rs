//! Voxel-spacing regressions for [`slic_itk_impl`] (#1214): the
//! centre-perturbation gradient and `ItkSlicFilter`'s spacing forwarding.

use super::super::{
    ConnectivityEnforcement, InitializationPerturbation, ItkSlicConfig, ItkSlicFilter,
};
use super::*;
use coeus_core::SequentialBackend;
use ritk_core::spatial::{Direction, Point, Spacing};
use ritk_image::Image as NativeImage;

type B = SequentialBackend;

/// Regression for #1214: the centre-perturbation gradient divides each
/// central difference by `2·spacing_d`, as ITK's `ThreadedPerturbClusters`
/// does. Expected indices come from an independent NumPy port of that rule.
#[test]
fn perturbation_gradient_uses_voxel_spacing() {
    #[rustfmt::skip]
    let image: [f32; 25] = [
        7.0, 2.0, 7.0, 6.0, 2.0,
        3.0, 8.0, 8.0, 6.0, 0.0,
        6.0, 2.0, 8.0, 9.0, 4.0,
        9.0, 7.0, 3.0, 8.0, 3.0,
        1.0, 5.0, 8.0, 6.0, 3.0,
    ];
    let shape = [5usize, 5];
    let center = [2i64, 2];
    assert_eq!(
        super::lowest_gradient_index(&image, &shape, &[1.0, 1.0], &center),
        vec![3, 2]
    );
    // Isotropic spacing only rescales the norm: same argmin.
    assert_eq!(
        super::lowest_gradient_index(&image, &shape, &[2.0, 2.0], &center),
        vec![3, 2]
    );
    // Anisotropic spacing reweights the axes and moves the argmin.
    assert_eq!(
        super::lowest_gradient_index(&image, &shape, &[4.0, 1.0], &center),
        vec![3, 3]
    );
}

/// Regression for #1214: `ItkSlicFilter` forwards the image spacing to the
/// perturbation step.
#[test]
fn itk_slic_filter_forwards_image_spacing() {
    let (nz, ny, nx) = (6usize, 9usize, 9usize);
    let values: Vec<f32> = (0..nz * ny * nx)
        .map(|i| ((i * 7919) % 97) as f32)
        .collect();
    let tensor = ritk_image::tensor::Tensor::<f32, B>::from_slice([nz, ny, nx], &values)
        .expect("test tensor is valid");
    let spacing = [3.0, 1.0, 1.0];
    let image = NativeImage::new(
        tensor,
        Point::new([0.0; 3]),
        Spacing::new(spacing),
        Direction::identity(),
    )
    .expect("fixture tensor has the declared rank");
    let config = ItkSlicConfig::new(3)
        .expect("infallible: validated precondition")
        .with_maximum_iterations(5)
        .expect("infallible: validated precondition")
        .with_initialization_perturbation(InitializationPerturbation::Enabled)
        .with_connectivity(ConnectivityEnforcement::Disabled);
    let actual = ItkSlicFilter::new(config)
        .apply(&image)
        .expect("infallible: validated precondition");
    let expected = slic_itk_impl(
        &values,
        &[nz, ny, nx],
        &[3, 3, 3],
        &spacing,
        10.0,
        5,
        true,
        false,
    );
    assert_eq!(
        actual
            .data_slice()
            .expect("invariant: contiguous host storage"),
        expected
    );
}
