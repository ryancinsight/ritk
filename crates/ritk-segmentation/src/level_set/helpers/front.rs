//! Forward-Euler evolution of a level set, shared by the solvers that move a
//! front along its normal.
//!
//! A solver supplies the rate of change `∂φ/∂t` at one voxel, given the
//! [`Stencil`] of φ there, and a [`Convergence`] marker. The engine owns the
//! loop: a stable time step, a slice-parallel update between two buffers, and the
//! convergence test. All of it is monomorphized, so neither the rate nor the
//! metric costs a call or a branch per voxel.
//!
//! [`edge_driven`] and [`speed_driven`] are the two equations in use.

use super::edges::EdgeFields;
use super::grid::{Grid, Stencil};
use ritk_core::spatial::Spacing;
use ritk_filter::StableSteps;

/// Check that the image and the level set share one shape, and return its grid.
pub(crate) fn checked_grid(
    image_dims: [usize; 3],
    phi_dims: [usize; 3],
    spacing: &Spacing<3>,
) -> anyhow::Result<Grid> {
    if image_dims != phi_dims {
        anyhow::bail!(
            "image shape {:?} and initial_phi shape {:?} must match",
            image_dims,
            phi_dims
        );
    }
    Ok(Grid::new(image_dims, spacing))
}

/// Threshold `phi` to the binary segmentation mask.
///
/// Polarity shared by all solvers of this engine: `1.0` where `phi < 0` (inside
/// the contour), `0.0` elsewhere. (Chan–Vese uses the opposite polarity and does
/// not run through this engine.)
pub(crate) fn binary_mask(phi: &[f64]) -> Vec<f32> {
    phi.iter()
        .map(|&v| if v < 0.0 { 1.0_f32 } else { 0.0_f32 })
        .collect()
}

/// How the per-slice rates of change reduce to a convergence verdict.
///
/// Implementations are zero-sized markers, so the metric is monomorphized into
/// the loop.
pub(crate) trait Convergence: Copy + Send + Sync + 'static {
    /// Fold one voxel's `∂φ/∂t` into its slice accumulator, which starts at zero.
    fn accumulate(local: &mut f64, rate: f64);
    /// Decide from the per-slice accumulators over `n` voxels.
    fn converged(accum: &[f64], n: usize, time_step: f64, tolerance: f64) -> bool;
}

/// `max |∂φ/∂t| < tolerance`: Laplacian, Threshold, and Shape Detection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaxAbsRate;

impl Convergence for MaxAbsRate {
    #[inline]
    fn accumulate(local: &mut f64, rate: f64) {
        *local = local.max(rate.abs());
    }

    #[inline]
    fn converged(accum: &[f64], _n: usize, _time_step: f64, tolerance: f64) -> bool {
        accum.iter().copied().fold(0.0_f64, f64::max) < tolerance
    }
}

/// `sqrt(Σ Δφ² / N) < tolerance` with the change `Δφ` of one whole time step —
/// ITK's `FiniteDifferenceImageFilter::GetRMSChange()` criterion, used by
/// Geodesic Active Contour.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RootMeanSquare;

impl Convergence for RootMeanSquare {
    #[inline]
    fn accumulate(local: &mut f64, rate: f64) {
        *local += rate * rate;
    }

    #[inline]
    fn converged(accum: &[f64], n: usize, time_step: f64, tolerance: f64) -> bool {
        time_step * (accum.iter().sum::<f64>() / n as f64).sqrt() < tolerance
    }
}

/// When to stop, and how far one iteration goes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Schedule {
    pub(crate) time_step: f64,
    pub(crate) max_iterations: usize,
    pub(crate) tolerance: f64,
}

/// Largest factor on each term of `∂φ/∂t` over the whole field.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    /// On `κ|∇φ|`.
    pub(crate) curvature: f64,
    /// On the upwind `|∇φ|`.
    pub(crate) normal: f64,
    /// `max Σ_a |v_a| / h_a` of the advection term `v·∇φ`.
    pub(crate) advection: f64,
}

impl Bounds {
    /// The rate that limits an explicit step, for [`StableSteps::at_rate`].
    ///
    /// With frozen coefficients `κ|∇φ| = Δφ − φ_nn` has a symbol between 0 and
    /// `4S` for `S = Σ 1/h²`, and an upwind term takes a weight `w` from the old
    /// value and gives it to its neighbours. An update that combines them does not
    /// amplify any frequency while `dt · (2·S·c + w) ≤ 1`. The upwind `|∇φ|` has
    /// at most two differences per axis and is 1-Lipschitz in their norm, so by
    /// Cauchy–Schwarz it takes at most `√(2S)`.
    fn rate(self, grid: Grid) -> f64 {
        let scale = grid.curvature_of_scale();
        2.0 * scale * self.curvature + (2.0 * scale).sqrt() * self.normal + self.advection
    }
}

/// Curvature flow, upwind speed and advection all vanish when the
/// six axial differences are zero. Mixed derivatives enter curvature
/// only through products with the central gradient.
#[inline]
fn flat_row(field: &[f64], grid: Grid, z: usize, y: usize, start: usize) -> bool {
    let [nz, ny, nx] = grid.dims;
    let value = field[start];
    let same = |i: usize| {
        let row = &field[i..i + nx];
        if row[0] != value || row[nx / 2] != value {
            return false;
        }
        // A reduction over the row lets the compiler compare several
        // neighbouring samples at once, with no approximate equality.
        row.iter()
            .fold(0_u8, |diff, &v| diff | u8::from(v != value))
            == 0
    };
    same(start)
        && (y == 0 || same(start - nx))
        && (y + 1 == ny || same(start + nx))
        && (z == 0 || same(start - ny * nx))
        && (z + 1 == nz || same(start + ny * nx))
}

/// Evolve `phi` under `rate` until `M` reports convergence or
/// `schedule.max_iterations` have elapsed. The supplied geometric rate
/// must vanish when all six axial differences are zero.
///
/// # Errors
///
/// If the time step is negative or not finite, or so long for this voxel spacing
/// that [`StableSteps`] refuses to split it, or a field sample is non-finite.
pub(crate) fn evolve_to_convergence<M: Convergence>(
    mut phi: Vec<f64>,
    grid: Grid,
    schedule: Schedule,
    bounds: Bounds,
    rate: impl Fn(usize, &Stencil<'_>) -> f64 + Send + Sync,
) -> anyhow::Result<Vec<f64>> {
    debug_assert_eq!(phi.len(), grid.len());
    anyhow::ensure!(
        phi.iter().all(|v| v.is_finite()),
        "initial level-set samples must be finite"
    );
    let steps = StableSteps::at_rate(schedule.time_step, bounds.rate(grid))?;
    let [nz, ny, nx] = grid.dims;
    let slice_len = ny * nx;
    let mut next = phi.clone();
    let mut accum = vec![0.0_f64; nz];

    // Measure elapsed time in units of the explicit stability limit so
    // splitting or halving the requested step does not double the frequency.
    let interval = (12.0 / (steps.dt * bounds.rate(grid))).ceil() as usize;
    // Centre the corrections in successive intervals. The first one also
    // establishes the flat far field for an unbounded input distance map.
    let first = interval.div_ceil(2).max(1);
    let mut refresh = first;
    let iterations = schedule.max_iterations.saturating_mul(steps.count);
    for step in 1..=iterations {
        let current = &phi;
        evolve_slices_with_metric(&mut next, &mut accum, slice_len, |z, slice| {
            let mut local = 0.0;
            for (y, row) in slice.chunks_exact_mut(nx).enumerate() {
                let start = z * slice_len + y * nx;
                if step > first && flat_row(current, grid, z, y, start) {
                    row.fill(current[start]);
                    continue;
                }
                for (x, out) in row.iter_mut().enumerate() {
                    let change = rate(start + x, &Stencil::new(current, grid, [z, y, x]));
                    *out = current[start + x] + steps.dt * change;
                    M::accumulate(&mut local, change);
                }
            }
            local
        });
        std::mem::swap(&mut phi, &mut next);
        if M::converged(&accum, phi.len(), schedule.time_step, schedule.tolerance) {
            break;
        }
        if step < iterations && step == refresh {
            anyhow::ensure!(
                phi.iter().all(|v| v.is_finite()),
                "non-finite level-set update"
            );
            maintain_distance(&mut phi, &mut next, grid);
            refresh = refresh.saturating_add(interval.max(1));
        }
    }
    anyhow::ensure!(
        phi.iter().all(|v| v.is_finite()),
        "non-finite level-set update"
    );
    Ok(phi)
}

/// Separable L1 upper bound before the local Euclidean correction.
/// Starting from the old field would let a flattened region act as a
/// second interface. Carry the sign at the destination, never the source.
fn extend_seeds(values: &mut [f64], grid: Grid, spacing: [f64; 3]) {
    let [_, ny, nx] = grid.dims;
    for (a, stride) in [ny * nx, nx, 1].into_iter().enumerate() {
        let n = grid.dims[a];
        if n <= 1 {
            continue;
        }
        let h = spacing[a];
        for block in values.chunks_exact_mut(stride * n) {
            for i in stride..block.len() {
                let d = block[i].abs().min(block[i - stride].abs() + h);
                block[i] = d.copysign(block[i]);
            }
            for i in (0..block.len() - stride).rev() {
                let d = block[i].abs().min(block[i + stride].abs() + h);
                block[i] = d.copysign(block[i]);
            }
        }
    }
}

/// Freeze interpolated crossings, then relax three layers of neighbours.
/// The two evolution buffers alternate. No third image, active lists or
/// per-voxel labels. Only the PDE update enters either convergence metric.
pub(super) fn maintain_distance(phi: &mut [f64], next: &mut [f64], grid: Grid) {
    let [nz, ny, nx] = grid.dims;
    if phi.is_empty() || !phi.iter().any(|&v| (v < 0.0) != (phi[0] < 0.0)) {
        return;
    }
    let spacing = grid.per_mm.map(f64::recip);
    let limit = [nz, ny, nx]
        .into_iter()
        .zip(spacing)
        .filter(|&(n, _)| n > 1)
        .map(|(n, h)| (0.5 * (n - 1) as f64).clamp(1.0, 10.0) * h)
        .fold(0.0, f64::max);
    let pass = |src: &[f64], dst: &mut [f64], initial: Option<f64>| {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            dst,
            ny * nx,
            |z, slice| {
                for (y, row) in slice.chunks_exact_mut(nx).enumerate() {
                    // A saturated row surrounded by the same plateau has
                    // no cut edge. Its unit-speed arrival would exceed the
                    // cap, so every pass maps the row back to itself.
                    let start = (z * ny + y) * nx;
                    if src[start].abs() == limit && flat_row(src, grid, z, y, start) {
                        row.fill(src[start]);
                        continue;
                    }
                    for (x, out) in row.iter_mut().enumerate() {
                        let stencil = Stencil::new(src, grid, [z, y, x]);
                        *out = stencil.redistance(spacing, initial).clamp(-limit, limit);
                    }
                }
            },
        );
    };
    pass(phi, next, Some(limit));
    extend_seeds(next, grid, spacing);
    pass(next, phi, None);
    pass(phi, next, None);
    pass(next, phi, None);
}

#[cfg(test)]
#[path = "tests_distance.rs"]
mod tests_distance;

/// Weights of the terms in [`edge_driven`] and [`speed_driven`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weights {
    pub(crate) propagation: f64,
    pub(crate) curvature: f64,
    pub(crate) advection: f64,
}

/// `∂φ/∂t = g·(w_c·κ − w_p)·|∇φ| + w_a·∇g·∇φ` with the edge-stopping field `g`.
pub(crate) fn edge_driven<M: Convergence>(
    phi: Vec<f64>,
    grid: Grid,
    schedule: Schedule,
    weights: Weights,
    edges: &EdgeFields,
) -> anyhow::Result<Vec<f64>> {
    let normal_rate = |i: usize, stencil: &Stencil<'_>| {
        let g = edges.g[i];
        let outward = weights.propagation * g;
        weights.curvature * g * stencil.curvature_flow() - outward * stencil.upwind(outward)
    };
    let mut bounds = Bounds {
        curvature: weights.curvature.abs(),
        normal: weights.propagation.abs(),
        advection: 0.0,
    };
    if weights.advection == 0.0 {
        return evolve_to_convergence::<M>(phi, grid, schedule, bounds, normal_rate);
    }
    let velocity = |i: usize| edges.gradient[i].map(|g| weights.advection * g);
    bounds.advection = (0..phi.len())
        .map(|i| {
            let v = velocity(i);
            (0..3).map(|a| v[a].abs() * grid.per_mm[a]).sum::<f64>()
        })
        .fold(0.0, f64::max);
    evolve_to_convergence::<M>(phi, grid, schedule, bounds, |i, stencil| {
        normal_rate(i, stencil) + stencil.advection(velocity(i))
    })
}

/// `∂φ/∂t = (w_c·κ + w_p·F)·|∇φ|` with a speed field `F` in `[−1, 1]`, negative
/// where the front expands.
pub(crate) fn speed_driven<M: Convergence>(
    phi: Vec<f64>,
    grid: Grid,
    schedule: Schedule,
    weights: Weights,
    speed: &[f64],
) -> anyhow::Result<Vec<f64>> {
    // Bound the actual coefficient. A normalised Laplacian can be far
    // below one throughout the image. Using its theoretical supremum
    // then splits stable steps and repeatedly re-seeds a slow interface.
    let peak = speed.iter().copied().map(f64::abs).fold(0.0, f64::max);
    let bounds = Bounds {
        curvature: weights.curvature.abs(),
        normal: weights.propagation.abs() * peak,
        advection: 0.0,
    };
    evolve_to_convergence::<M>(phi, grid, schedule, bounds, |i, stencil| {
        let inward = weights.propagation * speed[i];
        weights.curvature * stencil.curvature_flow() + inward * stencil.upwind(-inward)
    })
}

/// Fields below this many voxels are updated on one thread.
const PARALLEL_VOXELS: usize = 4096;

/// Evolve mutable z-slices and write one convergence metric per slice.
///
/// The field is partitioned into `slice_len`-element z-slices and paired with
/// `metrics`, one scalar per slice, so that a slice and its metric are written by
/// the same task.
pub(crate) fn evolve_slices_with_metric<F>(
    field: &mut [f64],
    metrics: &mut [f64],
    slice_len: usize,
    evolve: F,
) where
    F: Fn(usize, &mut [f64]) -> f64 + Send + Sync,
{
    if field.is_empty() || slice_len == 0 {
        return;
    }
    debug_assert_eq!(
        field.len().div_ceil(slice_len),
        metrics.len(),
        "one metric slot is required for each field slice"
    );

    let parallel = field.len() >= PARALLEL_VOXELS;
    let slices = field.chunks_mut(slice_len).zip(metrics.iter_mut());
    if !parallel {
        for (index, (slice, metric)) in slices.enumerate() {
            *metric = evolve(index, slice);
        }
        return;
    }
    // The items are slices, which moirai counts one by one, so the threshold is
    // two of them (#1473).
    let mut slices: Vec<(&mut [f64], &mut f64)> = slices.collect();
    moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<2>, _, _>(
        &mut slices,
        1,
        |index, chunk| {
            let (slice, metric) = &mut chunk[0];
            **metric = evolve(index, slice);
        },
    );
}
