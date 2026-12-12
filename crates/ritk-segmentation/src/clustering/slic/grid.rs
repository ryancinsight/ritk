//! Grid initialization and center perturbation for SLIC.

use super::coords::encode_coords;

/// Cluster center: intensity + spatial coordinates.
pub struct Center {
    pub intensity: f32,
    pub pos: Vec<f32>,
}

/// Number of grid positions `step/2 + n·step < extent` on one axis (at least
/// one: [`generate_grid_points`] falls back to the midpoint).
fn axis_count(extent: usize, step: usize) -> usize {
    let step = step.max(1);
    let half = step / 2;
    if half < extent {
        (extent - 1 - half) / step + 1
    } else {
        1
    }
}

/// Total number of grid points produced by `steps`.
fn grid_count(shape: &[usize], steps: &[usize]) -> usize {
    shape
        .iter()
        .zip(steps)
        .map(|(&extent, &step)| axis_count(extent, step))
        .product()
}

/// Adjust the per-axis grid steps so the seed grid has at most `k` points
/// while staying as close to `k` as the axes allow (#1194).
///
/// A floor-rounded step usually yields more than `k` points; truncating that
/// list in raster order would drop whole trailing planes of seeds. Instead the
/// step of the axis with the most points is enlarged until the grid fits, so
/// the seeds still span the whole image. If the grid then has fewer than `k`
/// points, the largest step is reduced while the count stays `≤ k`.
pub fn fit_steps(shape: &[usize], steps: &[usize], k: usize) -> Vec<usize> {
    let mut steps: Vec<usize> = steps.iter().map(|&s| s.max(1)).collect();
    let k = k.max(1);
    // Grow: coarsen the most-populated axis until the grid fits in k.
    while grid_count(shape, &steps) > k {
        let Some(axis) = (0..shape.len())
            .filter(|&d| axis_count(shape[d], steps[d]) > 1)
            .max_by_key(|&d| (axis_count(shape[d], steps[d]), std::cmp::Reverse(d)))
        else {
            break;
        };
        let before = axis_count(shape[axis], steps[axis]);
        while axis_count(shape[axis], steps[axis]) == before {
            steps[axis] += 1;
        }
    }
    // Shrink: refine the coarsest axis while the grid still fits in k.
    while grid_count(shape, &steps) < k {
        let mut candidates: Vec<usize> = (0..shape.len())
            .filter(|&d| steps[d] > 1 && shape[d] > steps[d])
            .collect();
        candidates.sort_by_key(|&d| (std::cmp::Reverse(steps[d]), d));
        let mut refined = false;
        for d in candidates {
            let mut trial = steps.clone();
            trial[d] -= 1;
            if grid_count(shape, &trial) <= k {
                steps = trial;
                refined = true;
                break;
            }
        }
        if !refined {
            break;
        }
    }
    steps
}

/// Initialize cluster centers on the regular grid given by `steps`, each
/// perturbed to the lowest-gradient voxel in a 3^ndim neighbourhood.
///
/// `steps` should come from [`fit_steps`], so the grid has at most `k`
/// points and covers the whole image.
///
/// # Panics
/// Panics if `ndim` is not in {2, 3}.
pub fn init_centers(
    data: &[f32],
    shape: &[usize],
    ndim: usize,
    steps: &[usize],
    gradient: &[f32],
    k: usize,
) -> Vec<Center> {
    match ndim {
        2 => init_centers_impl::<2>(data, shape, steps, gradient, k),
        3 => init_centers_impl::<3>(data, shape, steps, gradient, k),
        _ => panic!("init_centers: unsupported dimensionality {}", ndim),
    }
}

/// Const-generic implementation of [`init_centers`].
fn init_centers_impl<const D: usize>(
    data: &[f32],
    shape: &[usize],
    steps: &[usize],
    gradient: &[f32],
    k: usize,
) -> Vec<Center> {
    let shape_arr: [usize; D] = {
        let mut arr = [0usize; D];
        arr.copy_from_slice(shape);
        arr
    };
    let steps_arr: [usize; D] = {
        let mut arr = [0usize; D];
        arr.copy_from_slice(steps);
        arr
    };

    let mut grid_points: Vec<[usize; D]> = Vec::with_capacity(k);
    let mut current = [0usize; D];
    generate_grid_points(shape_arr, steps_arr, &mut grid_points, &mut current, 0);
    debug_assert!(
        grid_points.len() <= k.max(1),
        "fit_steps keeps the seed grid within k points"
    );

    let mut centers = Vec::with_capacity(k.min(grid_points.len()));
    for coords in grid_points.iter().take(k) {
        // Perturb to lowest-gradient voxel in 3^D neighbourhood.
        let best = perturb_center(coords, shape_arr, gradient);
        let best_flat = encode_coords(&best, shape_arr);

        centers.push(Center {
            intensity: data[best_flat],
            pos: best.iter().map(|&c| c as f32).collect(),
        });
    }

    centers
}

/// Recursively generate grid center positions.
///
/// For each axis, centers are placed at `step/2 + n*step` for n = 0,1,2,...
/// Fallback: if an axis is too small for any grid point, one is placed at
/// its midpoint.
fn generate_grid_points<const D: usize>(
    shape: [usize; D],
    steps: [usize; D],
    points: &mut Vec<[usize; D]>,
    current: &mut [usize; D],
    depth: usize,
) {
    if depth == D {
        points.push(*current);
        return;
    }
    let step = steps[depth].max(1);
    let half = step / 2;
    let mut pos = half;
    let mut any = false;
    while pos < shape[depth] {
        current[depth] = pos;
        generate_grid_points(shape, steps, points, current, depth + 1);
        pos += step;
        any = true;
    }
    // Fallback: if no point was placed on this axis, put one at midpoint.
    if !any && shape[depth] > 0 {
        current[depth] = shape[depth] / 2;
        generate_grid_points(shape, steps, points, current, depth + 1);
    }
}

/// Perturb a cluster center to the lowest-gradient voxel in a 3^D neighbourhood.
fn perturb_center<const D: usize>(
    center: &[usize; D],
    shape: [usize; D],
    gradient: &[f32],
) -> [usize; D] {
    let mut best_coords = *center;
    let mut best_grad = f32::MAX;
    let mut offset = [0isize; D];
    find_min_gradient(
        &mut offset,
        0,
        center,
        shape,
        gradient,
        &mut best_coords,
        &mut best_grad,
    );
    best_coords
}

/// Recursively enumerate a 3^D neighbourhood, tracking the minimum gradient.
fn find_min_gradient<const D: usize>(
    offset: &mut [isize; D],
    depth: usize,
    center: &[usize; D],
    shape: [usize; D],
    gradient: &[f32],
    best_coords: &mut [usize; D],
    best_grad: &mut f32,
) {
    if depth == D {
        let mut coords = [0usize; D];
        for d in 0..D {
            let c = center[d] as isize + offset[d];
            if c < 0 || c >= shape[d] as isize {
                return;
            }
            coords[d] = c as usize;
        }
        let flat = encode_coords(&coords, shape);
        let g = gradient[flat];
        if g < *best_grad {
            *best_grad = g;
            *best_coords = coords;
        }
        return;
    }

    for delta in -1isize..=1 {
        offset[depth] = delta;
        find_min_gradient(
            offset,
            depth + 1,
            center,
            shape,
            gradient,
            best_coords,
            best_grad,
        );
    }
}
