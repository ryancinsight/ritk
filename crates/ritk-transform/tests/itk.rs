//! ITK and SimpleITK differential tests. See generate_itk.py.
use coeus_autograd::Var;
use coeus_core::SequentialBackend as Cpu;
use coeus_nn::Module;
use ritk_image::tensor::Tensor;
use ritk_transform::{
    ChainedTransform, ItkComposite, ItkDescription as Desc, ItkTransform, Transform, TransformStep,
};
use serde::Deserialize;
#[derive(Deserialize)]
struct Case {
    description: Desc,
    x: Vec<f32>,
    y: Vec<f32>,
    dp: Vec<f32>,
    dx: Vec<f32>,
    weights: Vec<f32>,
}
fn record(line: std::fmt::Arguments<'_>) {
    use std::io::Write;
    if let Ok(path) = std::env::var("RITK_METRICS") {
        let mut output = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("metrics");
        writeln!(output, "{line}").expect("metrics row");
    }
}
fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!("itk.json")).expect("fixtures")
}
fn batch<const D: usize>(x: &[f32]) -> Tensor<f32, Cpu> {
    Tensor::from_slice_on([x.len() / D, D], x, &Cpu).expect("batch")
}
fn err(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    assert!(x.iter().all(|v| v.is_finite()));
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
fn verify<const D: usize>(c: Case) {
    let composite = ItkComposite {
        dimensionality: D,
        description: String::new(),
        transforms: vec![TransformStep::Itk(c.description)],
    };
    let saved = serde_json::to_string(&composite).expect("serialize");
    let mut decoded: ItkComposite = serde_json::from_str(&saved).expect("deserialize");
    assert!(decoded.validate_dimensionality().is_empty());
    let TransformStep::Itk(desc) = decoded.transforms.remove(0) else {
        panic!("expected ITK record")
    };
    let t = ItkTransform::<Cpu, D>::new(desc).expect("layout");
    let x = Var::new(batch::<D>(&c.x), true).expect("points");
    let y = t.forward(&x).expect("forward");
    y.backward_with_seed(batch::<D>(&c.weights))
        .expect("backward");
    let e = err(y.tensor.as_slice(), &c.y);
    let dp = err(
        t.parameters()[0].grad().expect("parameter grad").as_slice(),
        &c.dp,
    );
    let dx = err(x.grad().expect("point grad").as_slice(), &c.dx);
    record(format_args!(
        "{} D={D} y={e:e} dp={dp:e} dx={dx:e}",
        saved.split('"').nth(9).unwrap_or("case")
    ));
    assert!(e < 1e-5 && dp < 3e-5 && dx < 1e-5, "{saved}");
    let restored = ItkTransform::<Cpu, D>::new(t.description()).expect("snapshot");
    assert!(err(restored.transform_points(batch::<D>(&c.x)).as_slice(), &c.y) < 1e-5);
    if let Some(inv) = t.inverse() {
        let r = err(inv.transform_points(y.tensor).as_slice(), &c.x);
        record(format_args!("inverse={r:e}"));
        assert!(r < 1e-5);
    } else {
        assert!(saved.contains("Spline"));
    }
}
#[test]
fn differential() {
    for c in cases() {
        match c.description.implied_dimensionality() {
            Some(2) => verify::<2>(c),
            Some(3) => verify::<3>(c),
            _ => panic!("fixture dimensions"),
        }
    }
}

fn pair() -> (ItkTransform<Cpu, 2>, ItkTransform<Cpu, 2>) {
    let build = |x| ItkTransform::<Cpu, 2>::new(x).expect("transform");
    (
        build(Desc::Scale {
            parameters: vec![1.3, 0.7],
            fixed_parameters: vec![2., -1.],
        }),
        build(Desc::Similarity2D {
            parameters: vec![1.2, 0.4, -0.2, 0.7],
            fixed_parameters: vec![2., -1.],
        }),
    )
}
#[test]
fn composition_and_geometry() {
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    use ritk_spatial::{
        CartesianGridGeometry, ContinuousIndex, CoordinateMap, Direction, Point, Spacing,
    };
    let g = CartesianGridGeometry::new(
        &Point::new([2., -1.]),
        &Spacing::new([0.5, 2.]),
        &Direction::from_rows([[0., -1.], [1., 0.]]),
        &CoordinateMap::Cartesian,
    )
    .expect("geometry");
    let (a, b) = pair();
    // R(2 × 0.5, 1 × 2) + (2, -1) = (-2, 1) + (2, -1) = (0, 0) mm.
    let q = g.point(ContinuousIndex::new([2., 1.])).to_array();
    assert_eq!(q, [0., 0.]);
    let y = a.map_lps_mm(&[q.map(Length::from_unit::<Millimeter>)])[0]
        .map(|v| v.in_unit::<Millimeter>());
    assert!((y[0] + 0.6).abs() < 1e-6 && (y[1] + 0.3).abs() < 1e-6);
    let chain = ChainedTransform::<Cpu, _, _, 2>::new(a, b);
    let x = Var::new(batch::<2>(&[0., 0.]), true).expect("x");
    let z = chain.forward(&x).expect("composition");
    let expected = [
        1.8 - 1.2 * (2.6 * 0.4_f32.cos() + 0.7 * 0.4_f32.sin()),
        -0.3 + 1.2 * (-2.6 * 0.4_f32.sin() + 0.7 * 0.4_f32.cos()),
    ];
    assert!(err(z.tensor.as_slice(), &expected) < 1e-6);
    z.backward_with_seed(batch::<2>(&[1., 0.]))
        .expect("gradient");
    assert!(chain.parameters().iter().all(|p| p.grad().is_some()));
    assert!(
        err(
            x.grad().expect("point").as_slice(),
            &[1.2 * 1.3 * 0.4_f32.cos(), -1.2 * 0.7 * 0.4_f32.sin()]
        ) < 1e-6
    );
}
#[test]
fn invalid_parameters() {
    let build = ItkTransform::<Cpu, 2>::new;
    assert!(build(Desc::Scale {
        parameters: vec![0., 1.],
        fixed_parameters: vec![0.; 2]
    })
    .expect("scale")
    .inverse()
    .is_none());
    assert!(build(Desc::Similarity2D {
        parameters: vec![1.; 3],
        fixed_parameters: vec![0.; 2]
    })
    .is_err());
    assert!(build(Desc::ScaleLogarithmic {
        parameters: vec![1000.; 2],
        fixed_parameters: vec![0.; 2]
    })
    .is_err());
    assert!(build(Desc::ThinPlateSpline {
        dimension: 2,
        parameters: vec![0.; 6],
        fixed_parameters: vec![0.; 6]
    })
    .is_err());
    assert!(ItkTransform::<Cpu, 3>::new(Desc::Similarity3D {
        parameters: vec![1.; 7],
        fixed_parameters: vec![0.; 3]
    })
    .is_err());
}
#[test]
fn landmarks_and_updates() {
    fn check<const D: usize>(desc: Desc, x: &[f64], y: &[f64]) {
        let t = ItkTransform::<Cpu, D>::new(desc).expect("fit");
        let x: Vec<_> = x.iter().map(|v| *v as f32).collect();
        let y: Vec<_> = y.iter().map(|v| *v as f32).collect();
        assert!(err(t.transform_points(batch::<D>(&x)).as_slice(), &y) < 1e-5);
    }
    for case in cases() {
        match &case.description {
            Desc::ThinPlateSpline {
                parameters,
                fixed_parameters,
                dimension,
            }
            | Desc::ElasticBodySpline {
                parameters,
                fixed_parameters,
                dimension,
            }
            | Desc::VolumeSpline {
                parameters,
                fixed_parameters,
                dimension,
            } => {
                if *dimension == 2 {
                    check::<2>(case.description.clone(), parameters, fixed_parameters)
                } else {
                    check::<3>(case.description.clone(), parameters, fixed_parameters)
                }
            }
            _ => {}
        }
    }
    let (_, mut t) = pair();
    let v = Var::new(
        Tensor::from_slice_on([4], &[1., 0., 2., 3.], &Cpu).expect("identity plus translation"),
        true,
    )
    .expect("optimizer");
    t.load_parameters(&[v]);
    assert!(
        err(
            t.transform_points(batch::<2>(&[1., 1.])).as_slice(),
            &[3., 4.]
        ) < 1e-6
    );
}
#[test]
#[ignore = "manual CPU timing and grid export"]
fn timing_grid() {
    use ritk_transform::AffineTransform;
    use std::{hint::black_box, time::Instant};
    let (a, b) = pair();
    let chain = ChainedTransform::<Cpu, _, _, 2>::new(a, b.clone());
    let mut x = Vec::new();
    for i in -32..=32 {
        for j in -32..=32 {
            x.extend([i as f32 / 8., j as f32 / 8.]);
        }
    }
    let input = batch::<2>(&x);
    let grid = chain.transform_points(input.clone());
    if let Ok(path) = std::env::var("RITK_GRID") {
        use std::fmt::Write;
        let mut csv = String::new();
        for p in grid.as_slice().chunks_exact(2) {
            writeln!(csv, "{},{}", p[0], p[1]).expect("csv");
        }
        std::fs::write(path, csv).expect("grid");
    }
    let c = 1.2 * 0.4_f32.cos();
    let s = 1.2 * 0.4_f32.sin();
    let baseline = AffineTransform::<Cpu, 2>::new(
        batch::<2>(&[c, -s, s, c]),
        Tensor::from_slice_on([2], &[-0.2, 0.7], &Cpu).expect("translation"),
        Tensor::from_slice_on([2], &[2., -1.], &Cpu).expect("center"),
    );
    assert!(
        err(
            b.transform_points(input.clone()).as_slice(),
            baseline.transform_points(input.clone()).as_slice()
        ) < 2e-6
    );
    for i in 0..12 {
        for j in 0..2 {
            let candidate = (i + j) % 2 == 0;
            let start = Instant::now();
            for _ in 0..5 {
                black_box(if candidate {
                    b.transform_points(input.clone())
                } else {
                    baseline.transform_points(input.clone())
                });
            }
            record(format_args!(
                "round={i} similarity={candidate} ns_per_batch={}",
                start.elapsed().as_nanos() / 5
            ));
        }
    }
}
