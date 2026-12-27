//! Run as an isolated integration test. The workflow supplies the RITK
//! implementation immediately preceding the move to Coeus.
#[path = "provider_reference/core.rs"]
mod baseline;
use coeus_spatial::{distance_map, Grid3, Measure};
use ritk_core::alloc_probe::{allocations_during, peak_bytes_during, PeakTrackingAllocator};
use ritk_filter::distance;
use std::io::Write;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: PeakTrackingAllocator = PeakTrackingAllocator;

#[test]
fn signed_physical_distance() {
    let dims = [64, 96, 128];
    let spacing = [3., 0.75, 0.5];
    let grid = Grid3::new(dims, spacing).expect("physical geometry");
    let sites: Vec<_> = (0..grid.count()).map(|i| (i * 113 % 503) < 47).collect();
    let compute = |old: bool| {
        if !old {
            return distance_map(&sites, grid, Measure::Signed).expect("valid mask");
        }
        let inverted: Vec<_> = sites.iter().map(|v| !v).collect();
        let pos = baseline::euclidean_dt(&sites, dims, spacing);
        let neg = baseline::euclidean_dt(&inverted, dims, spacing);
        sites
            .iter()
            .zip(pos)
            .zip(neg)
            .map(|((&inside, p), n)| if inside { -n } else { p })
            .collect()
    };
    assert_eq!(compute(true), compute(false));
    let mut peak_heap = [0; 2];
    let mut allocations = [0; 2];
    let mut timings = [[0.; 9]; 2];
    for i in [1, 0] {
        let (_, idle) = peak_bytes_during(|| ());
        let ((result, calls), peak) = peak_bytes_during(|| allocations_during(|| compute(i == 1)));
        std::hint::black_box(result);
        peak_heap[i] = peak.saturating_sub(idle);
        allocations[i] = calls;
    }
    for r in 0..9 {
        for i in [r % 2, 1 - r % 2] {
            let start = Instant::now();
            let result = compute(i == 1);
            timings[i][r] = start.elapsed().as_secs_f64();
            std::hint::black_box(result);
        }
    }
    for samples in &mut timings {
        samples.sort_by(f64::total_cmp);
    }
    writeln!(std::io::stdout().lock(),
        "signed EDT [provider, RITK] heap={peak_heap:?}, calls={allocations:?}, seconds={timings:?}").expect("benchmark output");
    assert!(peak_heap[0] + 4 * grid.count() <= peak_heap[1]);
    assert!(allocations[0] <= allocations[1] + 4);
    assert!(timings[0][4] <= 1.15 * timings[1][4]);
}
