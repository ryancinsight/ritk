//! The run-length label kernels equal per-voxel evaluations of their
//! definitions (the module docs of `label_statistics`) and give the image
//! path's result for the same voxels in any run order.

use ritk_spatial::Spacing;

use crate::{
    compute_label_intensity_statistics_from_slices, label_intensity_statistics_of_runs,
    label_shape_statistics_extended_of_runs,
};

/// Long enough to span several parallel blocks of the slice path.
#[test]
fn intensity_path_matches_the_per_voxel_definitions() {
    let n = 70_000;
    let labels: Vec<f32> = (0..n).map(|i| ((i / 5 + i / 7) % 4) as f32).collect();
    let intensity: Vec<f32> = (0..n)
        .map(|i| ((i * 37) % 101) as f32 * 0.25 - 9.0)
        .collect();
    let stats = compute_label_intensity_statistics_from_slices(&labels, &intensity, 1);
    assert_eq!(stats.iter().map(|s| s.label).collect::<Vec<_>>(), [1, 2, 3]);
    for s in &stats {
        let values: Vec<f64> = (0..n)
            .filter(|&i| labels[i] as u32 == s.label)
            .map(|i| f64::from(intensity[i]))
            .collect();
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0);
        assert_eq!(s.count, values.len());
        assert_eq!(
            f64::from(s.min),
            values.iter().copied().fold(f64::INFINITY, f64::min)
        );
        assert_eq!(
            f64::from(s.max),
            values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        );
        // Quarter-integer values: every f64 sum is exact, so the f32 mean is too.
        assert_eq!(s.mean, mean as f32);
        assert!((f64::from(s.std) - variance.sqrt()).abs() < 1e-5 * variance.sqrt());
    }
}

#[test]
fn intensity_runs_kernel_equals_the_slice_path_in_any_run_order() {
    let labels: Vec<f32> = (0..210).map(|i| ((i * 7) % 5) as f32).collect();
    let intensity: Vec<f32> = (0..210).map(|i| ((i * 37) % 23) as f32 - 4.5).collect();
    for s in compute_label_intensity_statistics_from_slices(&labels, &intensity, 1) {
        let runs = (0..labels.len())
            .rev()
            .filter(|&i| labels[i] as u32 == s.label)
            .map(|i| i..i + 1);
        assert_eq!(
            label_intensity_statistics_of_runs(s.label, runs, &intensity, 1),
            Some(s)
        );
    }
    assert!(label_intensity_statistics_of_runs(1, std::iter::once(3..3), &intensity, 0).is_none());
}

/// A run that crosses a row end continues on the next row; no runs, no entry.
#[test]
fn a_run_across_rows_is_split_at_the_row_end() {
    let dims = [5, 6, 7];
    let spacing = Spacing::new([1.0, 1.0, 1.0]);
    let whole = label_shape_statistics_extended_of_runs(4, std::iter::once(5..9), dims, &spacing);
    let split = label_shape_statistics_extended_of_runs(4, [5..7, 7..9], dims, &spacing);
    assert_eq!(whole, split);
    assert_eq!(whole.map(|s| s.count), Some(4));
    assert!(label_shape_statistics_extended_of_runs(1, [], dims, &spacing).is_none());
}
