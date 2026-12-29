//! Physical f64 evaluation of the parameter records. Tensor batches round only
//! at the API boundary. No prefilter is applied to FFD control coefficients.
use super::{CompositeTransform, Transform, TransformDescription as Record};
use coeus_core::{Backend, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_tensor::Tensor;
use eunomia::{convert::IntegerTarget, FloatElement};
use ritk_interpolation::native::LinearStencil;
use ritk_spatial::{CartesianGridGeometry, CoordinateMap, Direction, Point, Spacing};
use ritk_statistics::information::parzen::cubic_bspline_weights;
use std::array::from_fn;
use std::sync::Arc;

/// Invalid parameter record. Step indices are zero based.
#[derive(Debug, thiserror::Error)]
pub enum TransformBuildError {
    /// Dimension or number of orientations does not agree with the records.
    #[error("expected a 2D or 3D chain with one orientation slot per step")]
    Dimension,
    /// Malformed record.
    #[error("transform {0}: {1}")]
    Step(usize, &'static str),
}

/// Extrapolation policy for dense displacement steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseBoundary {
    /// Extend the closest edge value (RITK default).
    Replicate,
    /// Apply zero displacement outside [-0.5, size - 0.5) along any axis.
    Itk,
}

/// Validated physical-space map. Cloning shares the immutable coefficient buffers.
#[derive(Clone, Debug)]
pub struct LiveComposite<const D: usize>(Arc<Prepared<D>>);
#[derive(Debug)]
struct Prepared<const D: usize> {
    records: CompositeTransform,
    boundary: DenseBoundary,
    grids: Vec<Option<CartesianGridGeometry<D>>>,
}

/// Static cubic free-form deformation on a Cartesian coefficient lattice.
#[derive(Clone, Debug)]
pub struct BSplineTransform<const D: usize>(LiveComposite<D>);

impl<const D: usize> BSplineTransform<D> {
    /// Consume an existing B-spline record. The default has x as fastest axis.
    pub fn new(record: Record) -> Result<Self, TransformBuildError> {
        Self::with_direction(record, None)
    }
    /// Direction columns follow tensor order, rows follow physical order.
    pub fn with_direction(
        record: Record,
        direction: Option<Direction<D>>,
    ) -> Result<Self, TransformBuildError> {
        if !matches!(record, Record::BSpline { .. }) {
            return Err(TransformBuildError::Step(0, "expected B-spline"));
        }
        let mut chain = CompositeTransform::new(D);
        chain.push(record);
        LiveComposite::with_directions(chain, &[direction]).map(Self)
    }
    /// Map a physical point. Outside the full cubic support domain return identity.
    #[must_use]
    pub fn map_point(&self, p: [f64; D]) -> [f64; D] {
        self.0.map_point(p)
    }
    /// Pass directly to an embedded writer without copying coefficients.
    #[must_use]
    pub fn into_composite(self) -> LiveComposite<D> {
        self.0
    }
}

impl CompositeTransform {
    /// Validate and prepare an axis-aligned description in application order.
    pub fn into_live<const D: usize>(self) -> Result<LiveComposite<D>, TransformBuildError> {
        let dirs = vec![None; self.transforms.len()];
        LiveComposite::with_directions(self, &dirs)
    }
}

impl<const D: usize> LiveComposite<D> {
    /// Supply an optional direction per step. Origin is physical (x,y,z).
    /// Sizes, spacing and component planes are tensor ordered (z,y,x).
    /// None on a lattice means the last index advances along physical x.
    pub fn with_directions(
        records: CompositeTransform,
        directions: &[Option<Direction<D>>],
    ) -> Result<Self, TransformBuildError> {
        Self::with_boundary(records, directions, DenseBoundary::Replicate)
    }

    /// Prepare the chain with an explicit dense displacement boundary rule.
    pub fn with_boundary(
        records: CompositeTransform,
        directions: &[Option<Direction<D>>],
        boundary: DenseBoundary,
    ) -> Result<Self, TransformBuildError> {
        if !matches!(D, 2 | 3) || records.dimensionality != D || directions.len() != records.len() {
            return Err(TransformBuildError::Dimension);
        }
        let mut grids = Vec::with_capacity(records.len());
        for (i, (record, &dir)) in records.transforms.iter().zip(directions).enumerate() {
            let grid = prepare(record, dir).map_err(|s| TransformBuildError::Step(i, s))?;
            grids.push(grid);
        }
        Ok(Self(Arc::new(Prepared {
            records,
            boundary,
            grids,
        })))
    }
    /// Dense displacement boundary rule used by all such steps in this chain.
    #[must_use]
    pub fn dense_boundary(&self) -> DenseBoundary {
        self.0.boundary
    }
    /// Borrow the source records. Orientations are carried separately by grids().
    #[must_use]
    pub fn records(&self) -> &CompositeTransform {
        &self.0.records
    }
    /// Geometry for each lattice step, None for matrix and offset steps.
    #[must_use]
    pub fn grids(&self) -> &[Option<CartesianGridGeometry<D>>] {
        &self.0.grids
    }
    /// Apply records first to last, using stack-only scratch.
    #[must_use]
    pub fn map_point(&self, p: [f64; D]) -> [f64; D] {
        // Select the boundary once. Native chains need no ITK extent tests.
        match self.dense_boundary() {
            DenseBoundary::Replicate => self.apply::<false>(p),
            DenseBoundary::Itk => self.apply::<true>(p),
        }
    }

    fn apply<const ITK: bool>(&self, mut p: [f64; D]) -> [f64; D] {
        for (step, grid) in self.records().transforms.iter().zip(self.grids()) {
            p = match step {
                Record::Translation { offset } => from_fn(|i| p[i] + offset[i]),
                Record::Rigid {
                    rotation,
                    translation,
                } => from_fn(|i| dot(&rotation[i * D..], p) + translation[i]),
                Record::Affine { matrix } => from_fn(|i| {
                    let row = &matrix[i * (D + 1)..];
                    dot(row, p) + row[D]
                }),
                Record::BSpline {
                    grid_dims,
                    components,
                    ..
                } => {
                    let idx = grid
                        .as_ref()
                        .expect("validated lattice")
                        .index(&Point::new(p))
                        .to_array();
                    cubic(p, idx, grid_dims, components)
                }
                Record::DisplacementField {
                    dims, components, ..
                } => {
                    let idx = grid
                        .as_ref()
                        .expect("validated lattice")
                        .index(&Point::new(p))
                        .to_array();
                    if ITK
                        && idx
                            .iter()
                            .zip(dims)
                            .any(|(&x, &n)| !(-0.5..f64::from_count(n) - 0.5).contains(&x))
                    {
                        continue;
                    }
                    let mut size = [1; 3];
                    size[3 - D..].copy_from_slice(dims);
                    let mut q = [0.; 3];
                    q[3 - D..].copy_from_slice(&idx);
                    let stencil = LinearStencil::new(size, q);
                    from_fn(|i| p[i] + stencil.sample(&components[D - 1 - i]))
                }
            }
        }
        p
    }
}
fn dot<const D: usize>(row: &[f64], p: [f64; D]) -> f64 {
    row.iter().zip(p).map(|(a, x)| a * x).sum()
}

pub(super) fn prepare<const D: usize>(
    record: &Record,
    dir: Option<Direction<D>>,
) -> Result<Option<CartesianGridGeometry<D>>, &'static str> {
    let valid = |x: &[f64], n| x.len() == n && x.iter().all(|v| v.is_finite());
    let (dims, origin, spacing, planes, min) = match record {
        Record::BSpline {
            grid_dims,
            grid_origin,
            grid_spacing,
            components,
        } => (grid_dims, grid_origin, grid_spacing, components, 4),
        Record::DisplacementField {
            dims,
            origin,
            spacing,
            components,
        } => (dims, origin, spacing, components, 1),
        other => {
            if dir.is_some() {
                return Err("direction on non-grid step");
            }
            let ok = match other {
                Record::Translation { offset } => valid(offset, D),
                Record::Rigid {
                    rotation,
                    translation,
                } => {
                    valid(rotation, D * D)
                        && valid(translation, D)
                        && Direction::<D>::from_rows(from_fn(|i| from_fn(|j| rotation[i * D + j])))
                            .is_proper_rotation()
                }
                Record::Affine { matrix } => {
                    valid(matrix, (D + 1) * (D + 1))
                        && matrix[D * (D + 1)..]
                            .iter()
                            .copied()
                            .eq((0..=D).map(|i| f64::from(i == D)))
                }
                _ => false,
            };
            return if ok {
                Ok(None)
            } else {
                Err("invalid affine-family parameters")
            };
        }
    };
    if dims.len() != D || dims.iter().any(|&n| n < min) || !valid(origin, D) || !valid(spacing, D) {
        return Err("invalid lattice shape or geometry");
    }
    let count = dims
        .iter()
        .try_fold(1usize, |v, &n| v.checked_mul(n))
        .ok_or("lattice size overflow")?;
    if planes.len() != D || !planes.iter().all(|x| valid(x, count)) {
        return Err("invalid component planes");
    }
    let direction = dir.unwrap_or_else(|| {
        Direction::from_rows(from_fn(|i| from_fn(|j| f64::from(i + j == D - 1))))
    });
    let spacing = Spacing::try_new(from_fn(|i| spacing[i])).map_err(|_| "invalid spacing")?;
    CartesianGridGeometry::new(
        &Point::new(from_fn(|i| origin[i])),
        &spacing,
        &direction,
        &CoordinateMap::Cartesian,
    )
    .map(Some)
    .map_err(|_| "invalid direction")
}

// Separable contraction of 16/64 coefficients. The upper endpoint uses the
// last complete cell at u=1. ITK allows four ULPs at this face only.
fn cubic<const D: usize>(
    p: [f64; D],
    idx: [f64; D],
    dims: &[usize],
    planes: &[Vec<f64>],
) -> [f64; D] {
    let mut w = [[0.; 4]; 3];
    let mut start = 0;
    for (a, &x) in idx.iter().enumerate() {
        let hi = dims[a] - 2;
        let upper = f64::from_count(hi);
        if !(1. ..=f64::from_bits(upper.to_bits() + 4)).contains(&x) {
            return p;
        }
        let cell = usize::from_truncated(x).min(hi - 1);
        w[3 - D + a] = cubic_bspline_weights(x.min(upper) - f64::from_count(cell));
        start = start * dims[a] + cell - 1;
    }
    let row = dims[D - 1];
    let slab = row * dims[D - 2];
    from_fn(|i| {
        // Offset each component once. Each row then has a single four-tap view.
        let data = &planes[D - 1 - i][start..];
        let plane = |k: usize| {
            let line = |j: usize| {
                let pos = k * slab + j * row;
                let v = data[pos..]
                    .first_chunk::<4>()
                    .expect("validated cubic support");
                w[2][0] * v[0] + w[2][1] * v[1] + w[2][2] * v[2] + w[2][3] * v[3]
            };
            (0..4).map(|j| w[1][j] * line(j)).sum::<f64>()
        };
        p[i] + if D == 2 {
            plane(0)
        } else {
            (0..4).map(|k| w[0][k] * plane(k)).sum()
        }
    })
}

impl<B: Backend + Default, const D: usize> Transform<B, D> for LiveComposite<D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn transform_points(&self, mut points: Tensor<f32, B>) -> Tensor<f32, B> {
        assert!(
            points.shape().len() == 2 && points.shape()[1] == D,
            "expected [N,D]"
        );
        points.make_contiguous().expect("materialize point view");
        for row in points
            .as_mut_slice()
            .expect("writable points")
            .chunks_exact_mut(D)
        {
            let p = self.map_point(from_fn(|i| f64::from(row[i])));
            row.copy_from_slice(&p.map(FloatElement::to_f32));
        }
        points
    }
}
impl<B: Backend + Default, const D: usize> Transform<B, D> for BSplineTransform<D>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn transform_points(&self, points: Tensor<f32, B>) -> Tensor<f32, B> {
        self.0.transform_points(points)
    }
}
