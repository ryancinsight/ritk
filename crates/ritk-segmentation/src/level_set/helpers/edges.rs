//! The edge map that stops a front, and the smoothing it starts from.

use super::grid::{map_stencils, Grid};

// ── Edge / speed functions ─────────────────────────────────────────────────────────

/// Edge stopping function.
///
/// ```text
/// g(s) = 1 / (1 + (s / k)²)
/// ```
///
/// # Invariant
///
/// ∀ s ≥ 0 : 0 < g(s) ≤ 1,  g(0) = 1,  lim_{s→∞} g(s) = 0.
pub(crate) fn compute_edge_stopping(grad_mag: &[f64], k: f64) -> Vec<f64> {
    let k2 = k * k;
    grad_mag
        .iter()
        .map(|&s| 1.0 / (1.0 + (s * s) / k2))
        .collect()
}

// ── Gaussian smoothing ─────────────────────────────────────────────────────────────

/// Separable 3-D Gaussian smoothing with clamped boundary conditions.
///
/// `sigma` is in voxels along z, y and x. The kernel radius is ⌈3σ⌉, and an axis
/// with σ = 0 is left alone.
pub(crate) fn gaussian_smooth(data: &[f64], dims: [usize; 3], sigma: [f64; 3]) -> Vec<f64> {
    let [_, ny, nx] = dims;
    let slice_len = ny * nx;
    let strides = [slice_len, nx, 1];
    let mut source = data.to_vec();
    let mut smoothed = vec![0.0_f64; data.len()];
    for axis in [2, 1, 0] {
        if sigma[axis] <= 0.0 {
            continue;
        }
        let radius = (3.0 * sigma[axis]).ceil() as usize;
        let kernel = ritk_filter::gaussian_kernel(sigma[axis], Some(radius));
        let (stride, last) = (strides[axis], dims[axis] as isize - 1);
        let from = &source;
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            &mut smoothed,
            slice_len,
            |z, slice| {
                for (i, out) in slice.iter_mut().enumerate() {
                    let position = [z, i / nx, i % nx][axis];
                    let line = z * slice_len + i - position * stride;
                    let first = position as isize - radius as isize;
                    *out = (first..)
                        .zip(&kernel)
                        .map(|(at, weight)| {
                            weight * from[line + at.clamp(0, last) as usize * stride]
                        })
                        .sum();
                }
            },
        );
        std::mem::swap(&mut source, &mut smoothed);
    }
    source
}

/// Precomputed edge-stopping field for the `∇g·∇φ` solvers:
/// smooth → |∇I| → `g = 1/(1+(|∇I|/k)²)` → `∇g`.
pub(crate) struct EdgeFields {
    /// Edge-stopping values `g(i) ∈ (0, 1]`.
    pub(crate) g: Vec<f64>,
    /// `∇g` per millimetre along z, y and x, by central differences.
    pub(crate) gradient: Vec<[f64; 3]>,
}

/// Build the [`EdgeFields`] of `image`, smoothed by `sigma` millimetres, with
/// `edge_k` in intensity per millimetre.
pub(crate) fn edge_stopping_fields(
    image: &[f64],
    grid: Grid,
    sigma: f64,
    edge_k: f64,
) -> EdgeFields {
    let smoothed = smooth_or_borrow(image, grid, sigma);
    let slope = map_stencils(&smoothed, grid, |stencil| {
        let [z, y, x] = stencil.gradient();
        (z * z + y * y + x * x).sqrt()
    });
    let g = compute_edge_stopping(&slope, edge_k);
    let gradient = map_stencils(&g, grid, |stencil| stencil.gradient());
    EdgeFields { g, gradient }
}

// ── Input helpers ───────────────────────────────────────────────────────────────────

/// Smooth `data` by `sigma` millimetres, or borrow it when `sigma ≤ 0`.
pub(crate) fn smooth_or_borrow(
    data: &[f64],
    grid: Grid,
    sigma: f64,
) -> std::borrow::Cow<'_, [f64]> {
    if sigma > 0.0 {
        let voxels = grid.per_mm.map(|per_mm| sigma * per_mm);
        std::borrow::Cow::Owned(gaussian_smooth(data, grid.dims, voxels))
    } else {
        std::borrow::Cow::Borrowed(data)
    }
}

/// Copy samples to the precision of the solvers.
pub(crate) fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}
