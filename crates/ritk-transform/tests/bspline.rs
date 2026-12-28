use coeus_core::SequentialBackend;
use coeus_tensor::{Tensor, Transpose};
use ritk_spatial::Direction;
use ritk_transform::{
    BSplineTransform, ChainedTransform, CompositeTransform, Transform, TransformDescription as R,
    TranslationTransform,
};

fn constant() -> R {
    R::BSpline {
        grid_dims: vec![7, 6],
        grid_origin: vec![0., 0.],
        grid_spacing: vec![1., 1.],
        components: vec![vec![-2.; 42], vec![1.; 42]],
    }
}
#[test]
fn support_endpoints_and_outside() {
    let t = BSplineTransform::<2>::new(constant()).expect("fixture");
    for x in [1., 2.125, 4., f64::from_bits(4f64.to_bits() + 4)] {
        let q = t.map_point([x, 2.]);
        assert!((q[0] - x - 1.).abs() < 1e-14 && q[1].abs() < 1e-14);
    }
    for x in [
        0.,
        1f64.next_down(),
        f64::from_bits(4f64.to_bits() + 5),
        1e90,
    ] {
        assert_eq!(t.map_point([x, 2.]), [x, 2.]);
    }
}
#[test]
fn chained_tensor_transposed_view_is_copy_on_write() {
    let b = SequentialBackend;
    let first = TranslationTransform::<_, 2>::new(
        Tensor::from_slice_on([2], &[1., 0.], &b).expect("offset"),
    );
    let second = BSplineTransform::<2>::new(constant()).expect("fixture");
    let chain = ChainedTransform::<_, _, _, 2>::new(first, second);
    let a = Tensor::from_slice_on([2, 3], &[0., 2., 4., 2., 3., 1.], &b).expect("points");
    let out = chain.transform_points(a.transpose());
    // A partition of unity in floating point can leave a tiny cancellation residual.
    assert_eq!(out.as_slice().len(), 6);
    for (got, want) in out.as_slice().iter().zip([2., 0., 4., 1., 5., 1.]) {
        assert!((got - want).abs() < 1e-12);
    }
    let view = a.transpose();
    let direct = chain.second.transform_points(view);
    assert_eq!(direct.as_slice(), &[0., 2., 3., 1., 5., -1.]);
    let shared = Tensor::from_slice_on([1, 2], &[2., 3.], &b).expect("points");
    let mapped = chain.second.transform_points(shared.clone());
    assert_eq!(mapped.as_slice(), &[3., 1.]);
    assert_eq!(shared.as_slice(), &[2., 3.]);
    assert_eq!(a.as_slice(), &[0., 2., 4., 2., 3., 1.]);
}
#[test]
fn rejects_bad_geometry_components_and_matrices() {
    for i in 0..6 {
        let mut record = constant();
        if let R::BSpline {
            grid_dims,
            grid_spacing,
            grid_origin,
            components,
        } = &mut record
        {
            match i {
                0 => grid_dims[0] = usize::MAX,
                1 => grid_dims[1] = 3,
                2 => grid_spacing[0] = 0.,
                3 => grid_origin[0] = f64::NAN,
                4 => components[0][0] = f64::INFINITY,
                _ => components[0].clear(),
            }
        }
        assert!(BSplineTransform::<2>::new(record).is_err());
    }
    assert!(BSplineTransform::<2>::with_direction(constant(), Some(Direction::zeros())).is_err());
    let mut c = CompositeTransform::new(2);
    c.push(R::Affine {
        matrix: vec![0.; 9],
    });
    assert!(c.into_live::<2>().is_err());
    let mut c = CompositeTransform::new(2);
    c.push(R::Rigid {
        rotation: vec![2., 0., 0., 1.],
        translation: vec![0.; 2],
    });
    assert!(c.into_live::<2>().is_err());
}
