use super::edges::{compute_edge_stopping, gaussian_smooth};
use super::front::{evolve_to_convergence, Bounds};
use super::*;
use ritk_core::spatial::Spacing;
use std::f64::consts::PI;

// ── Gaussian kernel ────────────────────────────────────────────────────────

#[test]
fn test_gaussian_kernel_normalised() {
    let kernel = ritk_filter::gaussian_kernel(1.5_f64, Some(5));
    let sum: f64 = kernel.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12, "kernel sum = {sum}");
}

#[test]
fn test_gaussian_kernel_length() {
    let kernel = ritk_filter::gaussian_kernel(1.0_f64, Some(5));
    assert_eq!(kernel.len(), 11);
}

#[test]
fn test_gaussian_kernel_symmetric() {
    let kernel = ritk_filter::gaussian_kernel(2.0_f64, Some(6));
    let n = kernel.len();
    for i in 0..n {
        assert!(
            (kernel[i] - kernel[n - 1 - i]).abs() < 1e-15,
            "asymmetry at i={i}: {} vs {}",
            kernel[i],
            kernel[n - 1 - i]
        );
    }
}

#[test]
fn test_gaussian_kernel_peak_at_center() {
    let kernel = ritk_filter::gaussian_kernel(1.0_f64, Some(3));
    let center = kernel.len() / 2;
    for (i, &w) in kernel.iter().enumerate() {
        if i != center {
            assert!(
                kernel[center] >= w,
                "center {} < kernel[{i}] = {w}",
                kernel[center]
            );
        }
    }
}

// ── Regularised Heaviside ──────────────────────────────────────────────────

#[test]
fn test_heaviside_at_zero() {
    assert!((regularised_heaviside(0.0, 1.0) - 0.5).abs() < 1e-15);
}

#[test]
fn test_heaviside_positive_large() {
    let h = regularised_heaviside(1e6, 1.0);
    assert!((h - 1.0).abs() < 1e-6, "H(1e6) = {h}");
}

#[test]
fn test_heaviside_negative_large() {
    let h = regularised_heaviside(-1e6, 1.0);
    assert!(h.abs() < 1e-6, "H(-1e6) = {h}");
}

#[test]
fn test_heaviside_monotone() {
    let vals: Vec<f64> = (-50..=50).map(|i| i as f64 * 0.1).collect();
    for w in vals.windows(2) {
        assert!(
            regularised_heaviside(w[1], 1.0) >= regularised_heaviside(w[0], 1.0),
            "monotonicity violated at z = {}",
            w[0]
        );
    }
}

// ── Regularised Dirac ──────────────────────────────────────────────────────

#[test]
fn test_dirac_peak_at_zero() {
    let eps = 1.0;
    let expected = 1.0 / (PI * eps);
    let got = regularised_dirac(0.0, eps);
    assert!(
        (got - expected).abs() < 1e-15,
        "delta(0,1) = {got}, expected {expected}"
    );
}

#[test]
fn test_dirac_positive_everywhere() {
    for i in -100..=100 {
        let z = i as f64 * 0.3;
        assert!(regularised_dirac(z, 1.0) > 0.0, "delta({z}) <= 0");
    }
}

#[test]
fn test_dirac_symmetric() {
    for i in 1..=50 {
        let z = i as f64 * 0.2;
        let d_pos = regularised_dirac(z, 1.0);
        let d_neg = regularised_dirac(-z, 1.0);
        assert!(
            (d_pos - d_neg).abs() < 1e-15,
            "asymmetry at z = {z}: {d_pos} vs {d_neg}"
        );
    }
}

// ── Curvature ──────────────────────────────────────────────────────────────

#[test]
fn test_curvature_flat_phi_is_zero() {
    let dims = [5, 5, 5];
    let n = 125;
    let phi = vec![7.0_f64; n];
    let mut kappa = vec![0.0_f64; n];
    compute_curvature_into(&phi, Grid::unit(dims), &mut kappa);
    for (i, &k) in kappa.iter().enumerate() {
        assert!(k.abs() < 1e-6, "kappa[{i}] = {k} for constant phi");
    }
}

#[test]
fn test_curvature_sphere_positive() {
    // Signed distance function for a sphere of radius R=3 centred in
    // an 11^3 grid.  Analytical mean curvature on the surface = 2/R.
    let side = 11_usize;
    let dims = [side, side, side];
    let n = side * side * side;
    let center = 5.0_f64;
    let r = 3.0_f64;

    let mut phi = vec![0.0_f64; n];
    for iz in 0..side {
        for iy in 0..side {
            for ix in 0..side {
                let dz = iz as f64 - center;
                let dy = iy as f64 - center;
                let dx = ix as f64 - center;
                phi[iz * side * side + iy * side + ix] = (dz * dz + dy * dy + dx * dx).sqrt() - r;
            }
        }
    }

    let mut kappa = vec![0.0_f64; n];
    compute_curvature_into(&phi, Grid::unit(dims), &mut kappa);

    let expected_kappa = 2.0 / r; // 0.6667
                                  // Check voxels on the surface (|phi| < 0.6).
    let mut checked = 0_usize;
    for iz in 1..side - 1 {
        for iy in 1..side - 1 {
            for ix in 1..side - 1 {
                let idx = iz * side * side + iy * side + ix;
                if phi[idx].abs() < 0.6 {
                    let err = (kappa[idx] - expected_kappa).abs();
                    assert!(
                        err < 0.15,
                        "kappa[{iz},{iy},{ix}] = {}, expected ~{expected_kappa}, err = {err}",
                        kappa[idx]
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "no surface voxels found");
}

// ── Edge stopping ──────────────────────────────────────────────────────────

#[test]
fn test_edge_stopping_at_zero() {
    let g = compute_edge_stopping(&[0.0], 1.0);
    assert!((g[0] - 1.0).abs() < 1e-15);
}

#[test]
fn test_edge_stopping_large_gradient() {
    let g = compute_edge_stopping(&[1e6], 1.0);
    assert!(g[0] < 1e-10, "g(1e6) = {}", g[0]);
}

#[test]
fn test_edge_stopping_bounded() {
    let vals: Vec<f64> = (0..200).map(|i| i as f64 * 0.5).collect();
    let g = compute_edge_stopping(&vals, 5.0);
    for (i, &gi) in g.iter().enumerate() {
        assert!(gi > 0.0, "g[{i}] = {gi} <= 0");
        assert!(gi <= 1.0, "g[{i}] = {gi} > 1");
    }
}

// ── Gaussian smoothing ─────────────────────────────────────────────────────

#[test]
fn test_gaussian_smooth_identity_for_constant() {
    let dims = [4, 5, 6];
    let n = 4 * 5 * 6;
    let data = vec![42.0_f64; n];
    let smoothed = gaussian_smooth(&data, dims, [1.5; 3]);
    for (i, &v) in smoothed.iter().enumerate() {
        assert!(
            (v - 42.0).abs() < 1e-10,
            "smoothed[{i}] = {v}, expected 42.0"
        );
    }
}

#[test]
fn test_gaussian_smooth_sigma_zero_is_identity() {
    let dims = [3, 3, 3];
    let data: Vec<f64> = (0..27).map(|i| i as f64).collect();
    let smoothed = gaussian_smooth(&data, dims, [0.0; 3]);
    assert_eq!(smoothed, data);
}

// ── Differences ────────────────────────────────────────────────────────────

/// `a·z + b·y + c·x + d` in millimetres on `grid`.
fn sample(grid: Grid, field: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    let [nz, ny, nx] = grid.dims;
    (0..nz * ny * nx)
        .map(|i| {
            let index = [i / (ny * nx), i / nx % ny, i % nx];
            field(std::array::from_fn(|a| index[a] as f64 / grid.per_mm[a]))
        })
        .collect()
}

fn anisotropic(dims: [usize; 3], spacing: [f64; 3]) -> Grid {
    Grid::new(dims, &Spacing::new(spacing))
}

#[test]
fn differences_of_a_ramp_are_its_slope_per_millimetre() {
    let grid = anisotropic([5, 6, 7], [3.0, 0.5, 0.8]);
    let ramp = sample(grid, |[z, y, x]| 2.0 * z - 3.0 * y + 0.25 * x + 7.0);
    let gradient = map_stencils(&ramp, grid, |stencil| stencil.gradient());
    let centre = (2 * 6 + 3) * 7 + 3;
    for (got, expected) in gradient[centre].iter().zip([2.0, -3.0, 0.25]) {
        assert!((got - expected).abs() < 1e-12, "{got} for {expected}");
    }
    // A boundary repeats its value, which halves the central difference.
    assert!((gradient[0][0] - 1.0).abs() < 1e-12);
}

#[test]
fn a_constant_field_has_no_differences() {
    let grid = anisotropic([4, 5, 6], [2.0, 1.0, 0.5]);
    let flat = vec![99.0_f64; grid.len()];
    let zero = map_stencils(&flat, grid, |stencil| {
        stencil.gradient() == [0.0; 3] && stencil.second() == [0.0; 3] && stencil.upwind(1.0) == 0.0
    });
    assert!(zero.into_iter().all(|zero| zero));
}

/// `sigma` and `edge_k` are physical, so one object gives one edge map however
/// finely it is sampled.
#[test]
fn the_edge_map_does_not_depend_on_the_sampling() {
    let ball = |[z, y, x]: [f64; 3]| {
        let square = (z - 12.0).powi(2) + (y - 12.0).powi(2) + (x - 12.0).powi(2);
        100.0 / (1.0 + (square.sqrt() - 6.0).exp())
    };
    let edge = |dims, spacing: [f64; 3]| {
        let grid = anisotropic(dims, spacing);
        let fields = edge_stopping_fields(&sample(grid, ball), grid, 1.5, 5.0);
        // 6 mm from the centre along x, on the surface.
        let [_, ny, nx] = dims;
        let index = [12.0, 12.0, 18.0].iter().zip(spacing);
        let [z, y, x]: [usize; 3] = index
            .map(|(mm, h)| (mm / h) as usize)
            .collect::<Vec<_>>()
            .try_into()
            .expect("three axes");
        fields.g[(z * ny + y) * nx + x]
    };
    let isotropic = edge([25, 25, 25], [1.0; 3]);
    let uneven = edge([13, 25, 49], [2.0, 1.0, 0.5]);
    assert!(
        (isotropic - uneven).abs() < 0.1 * isotropic,
        "g is {isotropic} on 1 mm voxels and {uneven} on 2 x 1 x 0.5 mm voxels"
    );
}

// ── Curvature, fronts and time steps ───────────────────────────────────────

/// Signed distance to a sphere of `radius` around the middle of the grid.
fn sphere(grid: Grid, radius: f64) -> Vec<f64> {
    let centre: [f64; 3] =
        std::array::from_fn(|a| (grid.dims[a] as f64 - 1.0) / 2.0 / grid.per_mm[a]);
    sample(grid, |at| {
        let square: f64 = at.iter().zip(centre).map(|(p, c)| (p - c).powi(2)).sum();
        square.sqrt() - radius
    })
}

#[test]
fn curvature_of_a_sphere_is_physical_on_uneven_voxels() {
    let grid = anisotropic([21, 41, 41], [3.0, 1.0, 1.0]);
    let mut kappa = vec![0.0_f64; grid.len()];
    compute_curvature_into(&sphere(grid, 12.0), grid, &mut kappa);
    let at = |z: usize, x: usize| kappa[(z * 41 + 20) * 41 + x];
    for (name, got) in [("equator", at(10, 32)), ("pole", at(14, 20))] {
        assert!((got - 2.0 / 12.0).abs() < 0.03, "{name}: {got}");
    }
}

/// Evolve by `∂φ/∂t = −outward·|∇φ|` for `time` in steps of `time_step`.
fn balloon(phi: Vec<f64>, grid: Grid, outward: f64, time_step: f64, time: f64) -> Vec<f64> {
    let schedule = Schedule {
        time_step,
        max_iterations: (time / time_step).round() as usize,
        tolerance: 0.0,
    };
    let bounds = Bounds {
        curvature: 0.0,
        normal: outward.abs(),
        advection: 0.0,
    };
    evolve_to_convergence::<MaxAbsRate>(phi, grid, schedule, bounds, |_, stencil| {
        -outward * stencil.upwind(outward)
    })
    .expect("stable step")
}

/// Two seeds 20 mm apart, each 5 mm in radius, grow for 10 units of time. A
/// central difference is zero at the ridge between them and kept a wall of one
/// voxel there for ever (#1191). The mirror image is a contracting front that has
/// to split at a pinch.
#[test]
fn fronts_merge_and_split() {
    let grid = Grid::unit([3, 3, 61]);
    let seeds = |sign: f64| {
        sample(grid, move |[_, _, x]| {
            sign * ((x - 20.0).abs().min((x - 40.0).abs()) - 5.0)
        })
    };
    let middle = (3 + 1) * 61 + 30;
    let merged = balloon(seeds(1.0), grid, 1.0, 0.05, 10.0)[middle];
    let split = balloon(seeds(-1.0), grid, -1.0, 0.05, 10.0)[middle];
    assert!(merged < -3.0, "ridge at {merged}");
    assert_eq!(merged, -split);
}

/// A sphere that grows by 3 mm stays a sphere on uneven voxels.
#[test]
fn a_front_moves_the_same_distance_along_every_axis() {
    let grid = anisotropic([17, 41, 41], [2.5, 1.0, 1.0]);
    let phi = balloon(sphere(grid, 8.0), grid, 1.0, 0.1, 3.0);
    // The surface from the middle outwards, by linear interpolation.
    let radius = |stride: usize, steps: usize, h: f64| {
        let middle = (8 * 41 + 20) * 41 + 20;
        let value = |i: usize| phi[middle + i * stride];
        let crossing = (0..steps).find(|&i| value(i) < 0.0 && value(i + 1) >= 0.0);
        let i = crossing.expect("a surface along the axis");
        (i as f64 + value(i) / (value(i) - value(i + 1))) * h
    };
    for (axis, got) in [("z", radius(41 * 41, 8, 2.5)), ("x", radius(1, 20, 1.0))] {
        assert!((got - 11.0).abs() < 0.35, "{axis}: {got} mm");
    }
}

/// The default step of 0.05 is about three times the stable one at 0.3 mm. Taken
/// whole it amplifies the noise without limit.
#[test]
fn curvature_flow_stays_stable_on_fine_voxels() {
    let grid = anisotropic([12; 3], [0.3; 3]);
    let mut phi = sphere(grid, 1.2);
    for (i, value) in phi.iter_mut().enumerate() {
        *value += 0.05 * f64::from(u8::from(i % 2 == 0));
    }
    let largest = |phi: &[f64]| phi.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let before = largest(&phi);
    let schedule = Schedule {
        time_step: 0.05,
        max_iterations: 200,
        tolerance: 0.0,
    };
    let weights = Weights {
        propagation: 0.0,
        curvature: 1.0,
        advection: 0.0,
    };
    let still = vec![0.0; grid.len()];
    let phi = speed_driven::<MaxAbsRate>(phi, grid, schedule, weights, &still).expect("splittable");
    assert!(largest(&phi) <= before, "{} from {before}", largest(&phi));
}
