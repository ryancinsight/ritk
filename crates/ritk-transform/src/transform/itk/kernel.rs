//! ITK landmark interpolation. The symmetric saddle system uses source
//! coordinates as optimizer parameters and target coordinates as fixed data.
use super::*;

#[derive(Clone, Copy)]
enum Kind {
    Thin,
    Volume,
    Elastic,
}
#[derive(Clone)]
pub(super) struct Fit<const D: usize> {
    kind: Kind,
    source: Vec<f64>,
    inverse: Array2<f64>,
    w: Vec<f64>,
}
fn delta(a: usize, b: usize) -> f64 {
    if a == b {
        1.
    } else {
        0.
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl<const D: usize> Fit<D> {
    pub(super) fn new(
        layout: &Desc,
        p: &[f32],
        fixed: &[f32],
    ) -> Result<Option<Self>, &'static str> {
        let kind = match layout {
            Desc::ThinPlateSpline { .. } => Kind::Thin,
            Desc::VolumeSpline { .. } => Kind::Volume,
            Desc::ElasticBodySpline { .. } => Kind::Elastic,
            _ => return Ok(None),
        };
        let m = p.len();
        let n = m + D * (D + 1);
        let source: Vec<_> = p.iter().copied().map(f64::from).collect();
        let mut fit = Self {
            kind,
            source,
            inverse: Array2::zeros([0, 0]),
            w: vec![0.; n],
        };
        let mut system = Array2::zeros([n, n]);
        for i in 0..m {
            let row = fit.row(fit.landmark(i), i % D, None);
            for j in 0..n {
                system[[i, j]] = row[j];
                system[[j, i]] = row[j];
            }
        }
        fit.inverse = leto_ops::inv(&system.view()).map_err(|_| "singular landmark system")?;
        let rhs: Vec<_> = fixed
            .iter()
            .zip(&fit.source)
            .map(|(a, b)| f64::from(*a) - b)
            .collect();
        fit.w = fit.solve(&rhs);
        for i in 0..n {
            let residual = (0..n).map(|j| system[[i, j]] * fit.w[j]).sum::<f64>()
                - rhs.get(i).copied().unwrap_or_default();
            if !residual.is_finite() || residual.abs() > 1e-7 * (1. + fit.w[i].abs()) {
                return Err("unstable landmark system");
            }
        }
        Ok(Some(fit))
    }
    fn landmark(&self, i: usize) -> &[f64] {
        let k = i / D * D;
        &self.source[k..k + D]
    }
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        (0..self.w.len())
            .map(|i| {
                b.iter()
                    .enumerate()
                    .map(|(j, x)| self.inverse[[i, j]] * x)
                    .sum()
            })
            .collect()
    }
    // A row of [G P], or its derivative in one physical coordinate.
    // At the cusp of the thin plate kernel choose the symmetric subgradient.
    fn row(&self, q: &[f64], o: usize, axis: Option<usize>) -> Vec<f64> {
        let mut row = vec![0.; self.w.len()];
        for (l, s) in self.source.chunks_exact(D).enumerate() {
            let u: [f64; D] = std::array::from_fn(|i| q[i] - s[i]);
            let r = dot(&u, &u).sqrt();
            if r == 0. {
                continue;
            }
            for j in 0..D {
                let d = delta(o, j);
                row[l * D + j] = match (self.kind, axis) {
                    (Kind::Thin, None) => d * r,
                    (Kind::Volume, None) => d * r * r * r,
                    (Kind::Elastic, None) => 8. * d * r * r * r - 3. * r * u[o] * u[j],
                    (Kind::Thin, Some(a)) => d * u[a] / r,
                    (Kind::Volume, Some(a)) => 3. * d * r * u[a],
                    (Kind::Elastic, Some(a)) => {
                        24. * d * r * u[a]
                            - 3. * (u[a] / r * u[o] * u[j]
                                + r * (delta(a, o) * u[j] + u[o] * delta(a, j)))
                    }
                };
            }
        }
        let m = self.source.len();
        for j in 0..D {
            row[m + j * D + o] = axis.map_or(q[j], |a| delta(a, j));
        }
        if axis.is_none() {
            row[m + D * D + o] = 1.;
        }
        row
    }
    // Differentiate L w = b: dw = L^-1 (db - dL w). Moving one
    // source changes both its evaluation rows and the transposed columns.
    fn sensitivities(&self) -> Vec<Vec<f64>> {
        let m = self.source.len();
        (0..m)
            .map(|k| {
                let mut b = vec![0.; self.w.len()];
                b[k] = -1.;
                for o in 0..D {
                    let i = k / D * D + o;
                    let row = self.row(self.landmark(k), o, Some(k % D));
                    b[i] -= dot(&row, &self.w);
                    for (j, x) in row.iter().enumerate() {
                        b[j] -= x * self.w[i];
                    }
                }
                self.solve(&b)
            })
            .collect()
    }
    fn evaluate(&self, x: &[f32], grad: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut y = Vec::with_capacity(x.len());
        let mut dx = Vec::new();
        let mut dp = Vec::new();
        let dw = if grad { self.sensitivities() } else { vec![] };
        for point in x.chunks_exact(D) {
            let q: [f64; D] = std::array::from_fn(|i| f64::from(point[i]));
            for o in 0..D {
                let row = self.row(&q, o, None);
                y.push((q[o] + dot(&row, &self.w)) as f32);
                if grad {
                    let partial: [Vec<f64>; D] = std::array::from_fn(|a| self.row(&q, o, Some(a)));
                    for (a, r) in partial.iter().enumerate() {
                        dx.push((delta(o, a) + dot(r, &self.w)) as f32);
                    }
                    for (k, w) in dw.iter().enumerate() {
                        let i = k / D * D;
                        dp.push(
                            (dot(&row, w) - dot(&partial[k % D][i..i + D], &self.w[i..i + D]))
                                as f32,
                        );
                    }
                }
            }
        }
        (y, dx, dp)
    }
}
impl<B: Backend + BackendOps<f32> + Default, const D: usize> ItkTransform<B, D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    // Attach first-order local differentials without a dense point-by-point Jacobian.
    pub(super) fn spline(&self, fit: &Fit<D>, x: &Var<f32, B>, grad: bool) -> Var<f32, B> {
        let n = x.tensor.shape()[0];
        let m = self.p.tensor.shape()[0];
        let (y, dx, dp) = fit.evaluate(x.tensor.as_slice(), grad);
        let mut y = Self::constant([n, D], &y);
        if !grad {
            return y;
        }
        let tangent = |v: &Var<f32, B>| {
            ad::sub(v, &Var::new(v.tensor.clone(), false).expect("detach")).expect("tangent")
        };
        let p = ad::reshape(&tangent(&self.p), [m, 1]).expect("column");
        let correction =
            ad::matmul(&Self::constant([n * D, m], &dp), &p).expect("landmark differential");
        y = ad::add(&y, &ad::reshape(&correction, [n, D]).expect("batch")).expect("source");
        let delta = tangent(x);
        for a in 0..D {
            let column = ad::slice(&delta, &[(0, n), (a, a + 1)]).expect("axis");
            let values: Vec<_> = dx.iter().skip(a).step_by(D).copied().collect();
            let contribution = ad::mul(
                &ad::broadcast_to(&column, vec![n, D]).expect("rows"),
                &Self::constant([n, D], &values),
            )
            .expect("point differential");
            y = ad::add(&y, &contribution).expect("point");
        }
        y
    }
}
