//! ITK optimizer layouts on RITK physical point batches.
//! Centers and translations use the input point unit. No voxel or axis conversion.
mod kernel;
use super::{
    RigidTransform, ScaleTransform, Transform, TransformDescription as Desc, VersorRigid3DTransform,
};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use coeus_autograd::{self as ad, Parameter, Var};
use coeus_core::{Backend, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_nn::Module;
use coeus_ops::BackendOps;
use leto::Array2;
use ritk_core::spatial::Point;
use ritk_image::tensor::Tensor;

/// A single flat optimizer vector plus the fixed ITK parameters.
#[derive(Clone)]
pub struct ItkTransform<B: Backend + BackendOps<f32>, const D: usize> {
    fit: Option<kernel::Fit<D>>,
    affine: Option<super::AffineTransform<B, D>>,
    layout: Desc,
    p: Var<f32, B>,
    fixed: Var<f32, B>,
}

fn parts(desc: &mut Desc) -> Option<(&mut Vec<f64>, &mut Vec<f64>)> {
    match desc {
        Desc::ThinPlateSpline {
            parameters,
            fixed_parameters,
            ..
        }
        | Desc::ElasticBodySpline {
            parameters,
            fixed_parameters,
            ..
        }
        | Desc::VolumeSpline {
            parameters,
            fixed_parameters,
            ..
        }
        | Desc::Scale {
            parameters,
            fixed_parameters,
        }
        | Desc::ScaleLogarithmic {
            parameters,
            fixed_parameters,
        }
        | Desc::Similarity2D {
            parameters,
            fixed_parameters,
        }
        | Desc::Similarity3D {
            parameters,
            fixed_parameters,
        }
        | Desc::CenteredRigid2D {
            parameters,
            fixed_parameters,
        }
        | Desc::CenteredEuler3D {
            parameters,
            fixed_parameters,
        }
        | Desc::CenteredAffine {
            parameters,
            fixed_parameters,
        }
        | Desc::ScaleSkewVersor3D {
            parameters,
            fixed_parameters,
        } => Some((parameters, fixed_parameters)),
        _ => None,
    }
}
impl<B: Backend + BackendOps<f32> + Default, const D: usize> ItkTransform<B, D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    /// Build from validated ITK parameters. Legacy descriptions retain their existing API.
    pub fn new(mut layout: Desc) -> Result<Self, &'static str> {
        if layout.implied_dimensionality() != Some(D) {
            return Err("invalid ITK dimensions or values");
        }
        let versor = matches!(
            layout,
            Desc::Similarity3D { .. } | Desc::ScaleSkewVersor3D { .. }
        );
        let log = matches!(layout, Desc::ScaleLogarithmic { .. });
        let (p, f) = parts(&mut layout).ok_or("unsupported layout")?;
        let make = |xs: &[f64], train| {
            let values: Vec<_> = xs.iter().map(|&x| x as f32).collect();
            if values.iter().any(|x| !x.is_finite()) {
                return Err("value outside tensor range");
            }
            Var::new(
                Tensor::from_slice_on([xs.len()], &values, &B::default())
                    .map_err(|_| "tensor allocation")?,
                train,
            )
            .map_err(|_| "variable creation")
        };
        let p = make(p, true)?;
        let fixed = make(f, false)?;
        if versor && p.tensor.as_slice()[..3].iter().map(|v| v * v).sum::<f32>() > 1.0 {
            return Err("invalid versor");
        }
        if log
            && p.tensor
                .as_slice()
                .iter()
                .any(|v| !v.exp().is_finite() || v.exp() == 0.)
        {
            return Err("invalid logarithmic scale");
        }
        let fit = kernel::Fit::new(&layout, p.tensor.as_slice(), fixed.tensor.as_slice())?;
        let mut out = Self {
            affine: None,
            fit,
            layout,
            p,
            fixed,
        };
        if out.fit.is_none()
            && !matches!(
                out.layout,
                Desc::Scale { .. } | Desc::ScaleLogarithmic { .. }
            )
        {
            let (m, c, t) = out.linear();
            out.affine = Some(super::AffineTransform::new(m.tensor, t.tensor, c.tensor));
        }
        Ok(out)
    }
    /// Snapshot the live optimizer vector, including any learned center.
    pub fn description(&self) -> Desc {
        let mut out = self.layout.clone();
        let (p, f) = parts(&mut out).expect("validated layout");
        for (value, &x) in p.iter_mut().zip(self.p.tensor.as_slice()) {
            *value = f64::from(x)
        }
        match self.layout {
            Desc::CenteredEuler3D { .. } => f[..3].copy_from_slice(&p[3..6]),
            Desc::CenteredAffine { .. } => f.copy_from_slice(&p[D * D..D * D + D]),
            _ => {}
        }
        out
    }
    /// Typed LPS bridge for descriptions whose physical coordinates are in mm.
    pub fn map_lps_mm(&self, points: &[[Length; D]]) -> Vec<[Length; D]> {
        let physical: Vec<_> = points
            .iter()
            .map(|p| Point::new(p.map(|x| x.in_unit::<Millimeter>())))
            .collect();
        self.map_points(&physical)
            .into_iter()
            .map(|p| p.to_array().map(Length::from_unit::<Millimeter>))
            .collect()
    }
    /// Map RITK physical points without a voxel-space conversion.
    pub fn map_points(&self, points: &[Point<D>]) -> Vec<Point<D>> {
        if points.is_empty() {
            return vec![];
        }
        let x: Vec<_> = points
            .iter()
            .flat_map(|q| q.as_slice().iter().map(|&v| v as f32))
            .collect();
        self.transform_points(
            Tensor::from_slice_on([points.len(), D], &x, &B::default()).expect("point batch"),
        )
        .as_slice()
        .chunks_exact(D)
        .map(|v| Point::new(std::array::from_fn(|i| f64::from(v[i]))))
        .collect()
    }
    fn constant<const N: usize>(shape: [usize; N], data: &[f32]) -> Var<f32, B> {
        Var::new(
            Tensor::from_slice_on(shape, data, &B::default()).expect("constant tensor"),
            false,
        )
        .expect("constant")
    }
    fn vector(&self, i: usize, n: usize) -> Var<f32, B> {
        ad::slice(&self.p, &[(i, i + n)]).expect("optimizer slice")
    }
    fn versor(&self) -> Var<f32, B> {
        let v = self.vector(0, 3);
        let r = ad::sum(&ad::mul(&v, &v).expect("square")).expect("norm");
        let w = ad::sqrt(
            &ad::sub(
                &Self::constant([1], &[1.]),
                &ad::reshape(&r, [1]).expect("scalar"),
            )
            .expect("versor domain"),
        )
        .expect("sqrt");
        VersorRigid3DTransform::rotation_from(&ad::cat(&[&v, &w], 0).expect("quaternion"))
    }
    fn linear(&self) -> (Var<f32, B>, Var<f32, B>, Var<f32, B>) {
        let v = |i, n| self.vector(i, n);
        let rot = |x| RigidTransform::<B, D>::rotation_from(&x);
        let scaled = |r, i| {
            ad::mul(
                &r,
                &ad::broadcast_to(
                    &ad::reshape(&v(i, 1), [1, 1]).expect("scalar matrix"),
                    vec![D, D],
                )
                .expect("uniform"),
            )
            .expect("similarity")
        };
        match self.layout {
            Desc::Similarity2D { .. } => (scaled(rot(v(1, 1)), 0), self.fixed.clone(), v(2, 2)),
            Desc::Similarity3D { .. } => (scaled(self.versor(), 6), self.fixed.clone(), v(3, 3)),
            Desc::CenteredRigid2D { .. } => (rot(v(0, 1)), v(1, 2), v(3, 2)),
            Desc::CenteredAffine { .. } => (
                ad::reshape(&v(0, D * D), [D, D]).expect("matrix"),
                v(D * D, D),
                v(D * D + D, D),
            ),
            Desc::CenteredEuler3D { .. } => {
                let r = if self.fixed.tensor.as_slice()[3] == 1. {
                    rot(v(0, 3))
                } else {
                    // ITK's default is ZXY. Factor as (Z X) Y using the existing ZYX builder.
                    let zero = Self::constant([1], &[0.]);
                    let zx = rot(ad::cat(&[&v(0, 1), &zero, &v(2, 1)], 0).expect("zx"));
                    let y = rot(ad::cat(&[&zero, &v(1, 1), &zero], 0).expect("y"));
                    ad::matmul(&zx, &y).expect("zxy")
                };
                (r, v(3, 3), v(6, 3))
            }
            Desc::ScaleSkewVersor3D { .. } => {
                let cells = [6, 9, 10, 11, 7, 12, 13, 14, 8].map(|i| v(i, 1));
                let m = ad::reshape(
                    &ad::cat(&cells.iter().collect::<Vec<_>>(), 0).expect("skew"),
                    [3, 3],
                )
                .expect("matrix");
                let identity = Self::constant([3, 3], &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
                (
                    ad::add(&self.versor(), &ad::sub(&m, &identity).expect("diagonal"))
                        .expect("skew"),
                    self.fixed.clone(),
                    v(3, 3),
                )
            }
            _ => unreachable!("linear family"),
        }
    }
    /// Apply while retaining Coeus point and optimizer gradients.
    pub fn transform_variables(&self, x: &Var<f32, B>) -> Var<f32, B> {
        let n = x.tensor.shape()[0];
        assert_eq!(x.tensor.shape(), [n, D]);
        if let Some(fit) = &self.fit {
            return self.spline(fit, x, true);
        }
        if matches!(
            self.layout,
            Desc::Scale { .. } | Desc::ScaleLogarithmic { .. }
        ) {
            let s = if matches!(self.layout, Desc::Scale { .. }) {
                self.p.clone()
            } else {
                ad::exp(&self.p).expect("scale")
            };
            return ScaleTransform::<B, D>::apply(&s, &self.fixed, x);
        }
        let (m, c, t) = self.linear();
        super::AffineTransform::<B, D>::apply(&m, &c, &t, x)
    }
}
impl<B: Backend + BackendOps<f32> + Default, const D: usize> Transform<B, D> for ItkTransform<B, D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn transform_points(&self, x: Tensor<f32, B>) -> Tensor<f32, B> {
        if let Some(fit) = &self.fit {
            assert_eq!(x.shape(), [x.shape()[0], D]);
            return self
                .spline(fit, &Var::new(x, false).expect("points"), false)
                .tensor;
        }
        if let Some(a) = &self.affine {
            return a.transform_points(x);
        }
        self.transform_variables(&Var::new(x, false).expect("points"))
            .tensor
    }
    fn inverse(&self) -> Option<Self> {
        if self.fit.is_some() {
            return None;
        }
        let mut desc = self.description();
        match &mut desc {
            Desc::Scale { parameters, .. } => {
                for x in parameters {
                    *x = x.recip()
                }
                return Self::new(desc).ok();
            }
            Desc::ScaleLogarithmic { parameters, .. } => {
                for x in parameters {
                    *x = -*x
                }
                return Self::new(desc).ok();
            }
            _ => {}
        }
        let (m, c, t) = self.linear();
        let mut a = Array2::zeros([D, D]);
        for i in 0..D {
            for j in 0..D {
                a[[i, j]] = f64::from(m.tensor.as_slice()[i * D + j]);
            }
        }
        let inv = leto_ops::inv(&a.view()).ok()?;
        let mut parameters = Vec::new();
        for i in 0..D {
            for j in 0..D {
                parameters.push(inv[[i, j]]);
            }
        }
        let fixed_parameters: Vec<_> = c.tensor.as_slice().iter().copied().map(f64::from).collect();
        parameters.extend_from_slice(&fixed_parameters);
        for i in 0..D {
            parameters.push(
                -(0..D)
                    .map(|j| inv[[i, j]] * f64::from(t.tensor.as_slice()[j]))
                    .sum::<f64>(),
            );
        }
        Self::new(Desc::CenteredAffine {
            parameters,
            fixed_parameters,
        })
        .ok()
    }
}
impl<B: Backend + BackendOps<f32> + Default, const D: usize> Module<f32, B> for ItkTransform<B, D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn parameters(&self) -> Vec<Var<f32, B>> {
        vec![self.p.clone()]
    }
    fn named_parameters(&self) -> Vec<Parameter<f32, B>> {
        vec![Parameter::new(self.p.clone(), "parameters")]
    }
    fn forward(
        &self,
        input: &Var<f32, B>,
    ) -> Result<Var<f32, B>, coeus_nn::ModuleError<<B as coeus_core::ComputeBackend>::Error>> {
        Ok(self.transform_variables(input))
    }
    fn load_parameters(&mut self, parameters: &[Var<f32, B>]) {
        assert_eq!(parameters.len(), 1);
        assert_eq!(parameters[0].tensor.shape(), self.p.tensor.shape());
        let mut layout = self.description();
        let (p, _) = parts(&mut layout).expect("layout");
        for (a, b) in p.iter_mut().zip(parameters[0].tensor.as_slice()) {
            *a = f64::from(*b);
        }
        let mut checked = Self::new(layout).expect("invalid optimizer update");
        checked.p = parameters[0].clone();
        *self = checked;
    }
}
