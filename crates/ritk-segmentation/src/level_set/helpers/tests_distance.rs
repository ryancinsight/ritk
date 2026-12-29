use super::{edge_driven, maintain_distance, EdgeFields, Grid, MaxAbsRate, Schedule, Weights};

#[test]
fn subvoxel_plane_is_independent_of_scale_spacing_and_axis() {
    for axis in 0..3 {
        let mut dims = [3; 3];
        dims[axis] = 15;
        let mut per_mm = [2.0; 3];
        per_mm[axis] = 1.0 / 3.0;
        let grid = Grid { dims, per_mm };
        let stride = [dims[1] * dims[2], dims[2], 1][axis];
        for scale in [0.001, 1000.0, -1.0] {
            let mut phi: Vec<_> = (0..grid.len())
                .map(|i| (i / stride % 15) as f64)
                .map(|z| (z - 6.25) * 3.0 * scale)
                .collect();
            let mut scratch = vec![0.0; grid.len()];
            for _ in 0..8 {
                maintain_distance(&mut phi, &mut scratch, grid);
            }
            for (i, &value) in phi.iter().enumerate() {
                let true_distance = ((i / stride % 15) as f64 - 6.25) * 3.0 * scale.signum();
                assert_eq!(value < 0.0, true_distance < 0.0);
                if true_distance.abs() < 10.0 {
                    assert!((value - true_distance).abs() < 1e-10, "{axis} {i} {value}");
                }
            }
        }
    }
}

#[test]
fn distance_maintenance_never_changes_mask_or_exact_zero() {
    let grid = Grid::unit([1, 1, 9]);
    let input = [-50.0, -0.2, 0.0, 0.3, 0.1, -0.2, 0.7, 0.0, -0.01];
    let mut phi = input;
    maintain_distance(&mut phi, &mut [0.0; 9], grid);
    for (before, after) in input.into_iter().zip(phi) {
        assert_eq!(before < 0.0, after < 0.0);
        assert_eq!(before == 0.0, after == 0.0);
        assert!(after.is_finite());
    }
}

#[test]
fn translation_survives_repeated_maintenance() {
    let grid = Grid::unit([1, 1, 161]);
    let phi = (0..161).map(|x| f64::from(x) - 20.25).collect();
    let edges = EdgeFields {
        g: vec![1.0; grid.len()],
        gradient: vec![[0.0; 3]; grid.len()],
    };
    let weights = Weights {
        propagation: 1.0,
        curvature: 0.0,
        advection: 0.0,
    };
    let schedule = Schedule {
        time_step: 0.05,
        max_iterations: 2000,
        tolerance: 0.0,
    };
    let field = edge_driven::<MaxAbsRate>(phi, grid, schedule, weights, &edges).expect("stable");
    let crossing = 120.0 + field[120] / (field[120] - field[121]);
    assert!(field[120] < 0.0 && field[121] > 0.0);
    assert!((crossing - 120.25).abs() < 0.05, "{crossing}");
}

#[test]
fn noisy_weak_edge_stays_local_over_six_thousand_steps() {
    let grid = Grid::unit([3, 5, 33]);
    let mut phi = Vec::new();
    let mut g = Vec::new();
    for i in 0..grid.len() {
        let x = (i % 33) as f64;
        let noise = ((i * 97 % 149) as f64 - 74.0) / 500.0;
        phi.push(x - 10.25 + noise);
        g.push(1.0 - 0.972 * (-0.5 * (x - 16.0).powi(2)).exp());
    }
    let gradient = super::super::grid::map_stencils(&g, grid, |s| s.gradient());
    let edges = EdgeFields { g, gradient };
    let weights = Weights {
        propagation: 0.6,
        curvature: 1.0,
        advection: 1.0,
    };
    for split in [1, 2, 4] {
        let schedule = Schedule {
            time_step: 0.05 / split as f64,
            max_iterations: 6000 * split,
            tolerance: 0.0,
        };
        let field = edge_driven::<MaxAbsRate>(phi.clone(), grid, schedule, weights, &edges)
            .expect("stable");
        for line in field.chunks_exact(33) {
            assert!(line.iter().all(|v| v.is_finite() && v.abs() < 20.0));
            assert!(line[..16].iter().all(|&v| v < 0.0));
            assert!(line[18..].iter().all(|&v| v > 0.0));
            let slope = line[17] - line[16];
            assert!((0.2..2.0).contains(&slope), "{split} {slope}");
        }
    }
}

#[test]
fn an_oblique_plane_has_unit_normal_even_with_one_uncut_axis() {
    let grid = Grid {
        dims: [1, 9, 9],
        per_mm: [1.0, 2.0, 1.0],
    };
    let mut phi: Vec<_> = (0..grid.len())
        .map(|i| {
            let y = (i / 9) as f64 - 4.0;
            let x = (i % 9) as f64 - 4.0;
            7.0 * (0.3 * y + 0.8 * x - 0.35)
        })
        .collect();
    let mut scratch = vec![0.0; grid.len()];
    maintain_distance(&mut phi, &mut scratch, grid);
    assert!((phi[40] + 0.35).abs() < 1e-12);
    assert!((phi[41] - 0.45).abs() < 1e-12);
}

#[test]
fn a_nonfinite_field_returns_an_error_before_ordering_seeds() {
    let grid = Grid::unit([1, 1, 3]);
    let edges = EdgeFields {
        g: vec![1.0; 3],
        gradient: vec![[0.0; 3]; 3],
    };
    let weights = Weights {
        propagation: 1.0,
        curvature: 0.0,
        advection: 0.0,
    };
    let schedule = Schedule {
        time_step: 0.05,
        max_iterations: 200,
        tolerance: 0.0,
    };
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let field = vec![-1.0, v, 1.0];
        assert!(edge_driven::<MaxAbsRate>(field, grid, schedule, weights, &edges).is_err());
    }
}

#[test]
fn skipped_columns_have_zero_axial_differences_even_at_block_boundaries() {
    for nx in [1, 7, 8, 15, 16, 17, 24, 33, 96] {
        let grid = Grid::unit([3, 3, nx]);
        let physical = super::physical_grid(grid).expect("physical grid");
        for (z, y) in [(0, 0), (1, 1), (2, 2)] {
            let start = (3 * z + y) * nx;
            let mut row = vec![f64::NAN; nx];
            let mut field = vec![-4.0; grid.len()];
            for i in 0..=field.len() {
                if i < field.len() {
                    field[i] = 4.0;
                }
                row.fill(f64::NAN);
                let active = super::active_columns(&field, physical, z, y, &mut row);
                for (x, &value) in row.iter().enumerate() {
                    if active.contains(&x) {
                        assert!(value.is_nan());
                    } else {
                        assert_eq!(value, field[start + x]);
                        let stencil = super::Stencil::new(&field, grid, [z, y, x]);
                        assert_eq!(stencil.upwind(1.0) + stencil.upwind(-1.0), 0.0);
                    }
                }
                if i < field.len() {
                    field[i] = -4.0;
                }
            }
        }
    }
}

#[test]
fn the_same_physical_speed_gives_the_same_steps_and_restoration_interval() {
    let grid = Grid::unit([3, 5, 25]);
    let phi: Vec<_> = (0..grid.len()).map(|i| (i % 25) as f64 - 6.25).collect();
    let solve = |scale: f64| {
        let speed: Vec<_> = (0..grid.len())
            .map(|i| ((i % 25) as f64 - 17.0) / (32.0 * scale))
            .collect();
        super::speed_driven::<MaxAbsRate>(
            phi.clone(),
            grid,
            Schedule {
                time_step: 0.1,
                max_iterations: 160,
                tolerance: 0.0,
            },
            Weights {
                propagation: scale,
                curvature: 0.0,
                advection: 0.0,
            },
            &speed,
        )
        .expect("bounded speed")
    };
    let field = solve(1.0);
    assert!(field[9] < 0.0);
    assert_eq!(field, solve(16.0));
}
