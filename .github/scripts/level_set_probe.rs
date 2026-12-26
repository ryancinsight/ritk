//! Copied into helpers by level-set-qualification.yml, alongside the
//! immutable pre-maintenance implementation. Isolate the global allocator.
use super::edges::EdgeFields;
use super::{baseline, front, Grid};
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: PeakTrackingAllocator = PeakTrackingAllocator;

fn solve(old: bool, grid: Grid, phi: Vec<f64>, edges: &EdgeFields, steps: usize) -> Vec<f64> {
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
                    propagation: 0.85,
                    curvature: 1.0,
                    advection: 0.0,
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
fn sparse_field_reference() {
    let root = std::path::PathBuf::from(std::env::var_os("RUNNER_TEMP").expect("reference path"));
    for (name, spacing) in [("iso", [1.0; 3]), ("aniso", [2.0, 1.0, 0.75])] {
        let grid = Grid {
            dims: [17, 33, 41],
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
        let edges = EdgeFields {
            g: floats("speed"),
            gradient: vec![[0.0; 3]; grid.len()],
        };
        for old in [true, false] {
            let field = solve(old, grid, phi.clone(), &edges, 2000);
            assert!(field.iter().all(|v| v.is_finite()));
            let count = field.iter().filter(|&&v| v < 0.0).count();
            let overlap = field.iter().zip(&reference).filter(|&(v, m)| *v < 0.0 && *m == 1).count();
            let dice = 2.0 * overlap as f64 / (count + target) as f64;
            println!("ITK {name} old={old} n={count} expected={target} dice={dice}");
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
    let mut times = [[0.0; 5]; 2];
    for old in [true, false] {
        drop(solve(old, grid, phi.clone(), &edges, 40));
        let (_, idle) = peak_bytes_during(|| ());
        let ((field, calls), peak) = peak_bytes_during(|| {
            allocations_during(|| solve(old, grid, phi.clone(), &edges, 40))
        });
        let heap = peak.saturating_sub(idle);
        println!("heap old={old} bytes={heap} calls={calls}");
        assert!(heap >= 16 * grid.len() && heap < 20 * grid.len());
        assert!(field.iter().all(|x| x.is_finite()));
    }
    for round in 0..5 {
        for old in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let field = solve(old, grid, phi.clone(), &edges, 40);
            times[usize::from(old)][round] = start.elapsed().as_secs_f64();
            std::hint::black_box(field);
        }
    }
    for samples in &mut times {
        samples.sort_by(f64::total_cmp);
    }
    let ratio = times[0][2] / times[1][2];
    println!("seconds candidate={:?} baseline={:?} ratio={ratio}", times[0], times[1]);
}
