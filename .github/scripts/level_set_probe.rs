//! Copied into helpers by level-set-qualification.yml, alongside the
//! immutable pre-maintenance implementation. Isolate the global allocator.
use super::edges::EdgeFields;
use super::{baseline, front, Grid};
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use std::time::Instant;
use std::io::Write;

#[global_allocator]
static ALLOCATOR: PeakTrackingAllocator = PeakTrackingAllocator;

fn solve(old: bool, grid: Grid, phi: Vec<f64>, edges: &EdgeFields, steps: usize, gac: bool, propagation: f64) -> Vec<f64> {
    macro_rules! run {
        ($engine:ident) => {
            $engine::edge_driven::<$engine::MaxAbsRate>(
                phi,
                grid,
                $engine::Schedule {
                    time_step: 0.05,
                    max_iterations: steps,
                    tolerance: 0.0,
                },
                $engine::Weights {
                    propagation,
                    curvature: 1.0,
                    advection: if gac { 1.0 } else { 0.0 },
                },
                edges,
            )
            .expect("stable schedule")
        };
    }
    if old {
        run!(baseline)
    } else {
        run!(front)
    }
}

#[test]
fn match_subvoxel_itk() {
    let root = std::path::PathBuf::from(std::env::var_os("RUNNER_TEMP").expect("reference path"));
    for axis in 0..3 {
        let mut dims = [3; 3];
        dims[axis] = 15;
        let mut per_mm = [2.0; 3];
        per_mm[axis] = 1.0 / 3.0;
        let grid = Grid { dims, per_mm };
        let stride = [dims[1] * dims[2], dims[2], 1][axis];
        let mut phi: Vec<_> = (0..grid.len())
            .map(|i| f64::from((((i / stride % 15) as f64 - 6.25) * 0.003) as f32))
            .collect();
        let raw = std::fs::read(root.join(format!("plane{axis}.f32"))).expect("ITK distances");
        assert_eq!(raw.len(), 4 * grid.len());
        let mut scratch = vec![0.0; grid.len()];
        front::maintain_distance(&mut phi, &mut scratch, grid);
        let mut error = 0.0_f64;
        for (value, chunk) in phi.iter().zip(raw.chunks_exact(4)) {
            let reference = f64::from(f32::from_le_bytes(chunk.try_into().expect("float")));
            if reference.abs() < 10.0 {
                error = error.max((value - reference).abs());
            }
        }
        writeln!(std::io::stdout().lock(), "ITK plane {axis} maximum absolute error {error} mm").expect("write benchmark measurement");
        assert!(error < 1e-5);
    }
}

#[test]
fn capture_at_eighty() {
    let grid = Grid::unit([9, 9, 33]);
    let root = std::path::PathBuf::from(std::env::var_os("RUNNER_TEMP").expect("reference path"));
    let reference = std::fs::read(root.join("gac-plane.mask")).expect("ITK mask");
    let load = |tag| -> Vec<f64> {
        let raw = std::fs::read(root.join(format!("gac-plane.{tag}"))).expect("fixture");
        raw.chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("float"))))
            .collect()
    };
    let phi = load("phi");
    let g = load("speed");
    let gradient = super::grid::map_stencils(&g, grid, |s| s.gradient());
    let edges = EdgeFields { g, gradient };
    let line = (4 * 9 + 4) * 33;
    let itk = reference[line..line + 33].iter().rposition(|&x| x == 1).expect("ITK front");
    for steps in [1600, 2000, 6000] {
        for old in [true, false] {
            let field = solve(old, grid, phi.clone(), &edges, steps, true, 0.6);
            let last = field[line..line + 33].iter().rposition(|&v| v < 0.0).expect("front");
            writeln!(std::io::stdout().lock(), "ITK plane {steps} old={old} last={last} itk={itk}").expect("write benchmark measurement");
            if old {
                assert!(last > 18);
            } else {
                assert!(last.abs_diff(itk) <= 1 && last.abs_diff(16) <= 1);
            }
        }
    }
}

#[test]
fn sparse_field_reference() {
    let root = std::path::PathBuf::from(std::env::var_os("RUNNER_TEMP").expect("reference path"));
    for (name, spacing) in [
        ("shape-iso", [1.0; 3]),
        ("shape-aniso", [1.5, 1.0, 0.875]),
        ("gac-iso", [1.0; 3]),
        ("gac-aniso", [1.5, 1.0, 0.875]),
    ] {
        let gac = name.starts_with("gac");
        let grid = Grid {
            dims: [25; 3],
            per_mm: spacing.map(f64::recip),
        };
        let load = |tag| std::fs::read(root.join(format!("{name}.{tag}"))).expect("ITK fixture");
        let floats = |tag| -> Vec<f64> {
            let raw = load(tag);
            assert_eq!(raw.len(), 4 * grid.len());
            raw.chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("float"))))
                .collect()
        };
        let reference = load("mask");
        let target = reference.iter().filter(|&&v| v == 1).count();
        assert_eq!(reference.len(), grid.len());
        let phi = floats("phi");
        let g = floats("speed");
        let gradient = super::grid::map_stencils(&g, grid, |s| s.gradient());
        let edges = EdgeFields { g, gradient };
        for old in [true, false] {
            let field = solve(old, grid, phi.clone(), &edges, 2000, gac, 0.85);
            assert!(field.iter().all(|v| v.is_finite()));
            let count = field.iter().filter(|&&v| v < 0.0).count();
            let overlap = field.iter().zip(&reference).filter(|&(v, m)| *v < 0.0 && *m == 1).count();
            let dice = 2.0 * overlap as f64 / (count + target) as f64;
            let radius = field.iter().enumerate().filter(|(_, v)| **v < 0.0).map(|(i, _)| {
                let xyz = [i / 625, i / 25 % 25, i % 25];
                (0..3).map(|a| ((xyz[a] as f64 - 12.0) * spacing[a]).powi(2)).sum::<f64>().sqrt()
            }).fold(0.0, f64::max);
            writeln!(std::io::stdout().lock(), "ITK {name} old={old} n={count} expected={target} dice={dice} radius={radius}").expect("write benchmark measurement");
            if !old && gac {
                assert!(dice > 0.95 && radius < 8.5);
            }
            if !old && !gac {
                assert!(radius > 8.5 && dice > 0.85 && target > grid.len() / 2);
            }
        }
    }
}

#[test]
fn paired_time_and_heap() {
    let grid = Grid::unit([96; 3]);
    let edges = EdgeFields {
        g: vec![1.0; grid.len()],
        gradient: vec![[0.0; 3]; grid.len()],
    };
    let phi: Vec<_> = (0..grid.len()).map(|i| {
        let d = |x: usize| (x as f64 - 47.5).powi(2);
        (d(i / 9216) + d(i / 96 % 96) + d(i % 96)).sqrt() - 22.0
    }).collect();
    compare(grid, &phi, &edges, 40, false);
    let g: Vec<_> = phi.iter().map(|v| 1.0 - 0.972 * (-0.5 * ((v - 3.0) / 0.8).powi(2)).exp()).collect();
    let gradient = super::grid::map_stencils(&g, grid, |s| s.gradient());
    compare(grid, &phi, &EdgeFields { g, gradient }, 160, true);
}

fn compare(grid: Grid, phi: &[f64], edges: &EdgeFields, steps: usize, gac: bool) {
    let mut times = [[0.0; 5]; 2];
    let mut baseline = (0, 0);
    for old in [true, false] {
        drop(solve(old, grid, phi.to_vec(), edges, steps, gac, 0.85));
        let (_, idle) = peak_bytes_during(|| ());
        let ((field, calls), peak) = peak_bytes_during(|| {
            allocations_during(|| solve(old, grid, phi.to_vec(), edges, steps, gac, 0.85))
        });
        let heap = peak.saturating_sub(idle);
        writeln!(std::io::stdout().lock(), "heap old={old} steps={steps} bytes={heap} calls={calls}").expect("write benchmark measurement");
        assert!(heap >= 16 * grid.len() && heap < 20 * grid.len());
        if old {
            baseline = (heap, calls);
        } else {
            assert!(heap <= baseline.0 + 65536 && calls + steps <= baseline.1 + 4);
        }
        assert!(field.iter().all(|x| x.is_finite()));
    }
    for round in 0..5 {
        for old in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let field = solve(old, grid, phi.to_vec(), edges, steps, gac, 0.85);
            times[usize::from(old)][round] = start.elapsed().as_secs_f64();
            std::hint::black_box(field);
        }
    }
    for samples in &mut times {
        samples.sort_by(f64::total_cmp);
    }
    let ratio = times[0][2] / times[1][2];
    writeln!(std::io::stdout().lock(), "seconds candidate={:?} baseline={:?} ratio={ratio} steps={steps}", times[0], times[1]).expect("write benchmark measurement");
    assert!(ratio < 1.15, "sustained runtime regression: {ratio}");
}
