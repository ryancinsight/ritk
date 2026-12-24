//! The run scanner splits rows into maximal runs of equal key.

use super::*;

#[test]
fn runs_are_maximal_and_cover_the_row() {
    let row = [0.0, 0.0, 2.0, 2.5, 2.0, 7.0, 0.0];
    let mut runs = Vec::new();
    let Ok(()) = try_for_each_run(&row, label_key, |run, label| {
        runs.push((run, label));
        Ok::<(), Infallible>(())
    });
    // 2.5 truncates to label 2, so 2.0, 2.5, 2.0 form one run.
    assert_eq!(runs, [(0..2, 0), (2..5, 2), (5..6, 7), (6..7, 0)]);
}

#[test]
fn the_first_error_stops_the_scan() {
    let row = [1.0, 2.0, 3.0];
    let mut seen = 0;
    let result = try_for_each_run(&row, f32::to_bits, |_, bits| {
        seen += 1;
        if f32::from_bits(bits) == 2.0 {
            Err("two")
        } else {
            Ok(())
        }
    });
    assert_eq!((result, seen), (Err("two"), 2));
}

#[test]
fn label_runs_split_at_row_ends_and_skip_background() {
    // Two rows of 3: [1 1 1 | 1 0 2]; the label-1 run does not cross rows.
    let labels = [1.0, 1.0, 1.0, 1.0, 0.0, 2.0];
    let runs = label_runs(&labels, 3);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[&1], [0..3, 3..4]);
    assert_eq!(runs[&2].len(), 1);
    assert_eq!(runs[&2][0], 5..6);
    assert!(label_runs(&labels, 0).is_empty());
}

#[test]
fn label_runs_stay_in_scan_order_across_parallel_chunks() {
    let labels: Vec<f32> = (0..1 << 16).map(|i| ((i / 3) % 4) as f32).collect();
    let runs = label_runs(&labels, 64);
    for (label, label_runs) in &runs {
        assert!(
            label_runs.is_sorted_by_key(|run| run.start),
            "label {label}"
        );
        assert!(label_runs
            .iter()
            .flat_map(Clone::clone)
            .all(|i| labels[i] as u32 == *label));
    }
    let voxels: usize = runs.values().flatten().map(ExactSizeIterator::len).sum();
    assert_eq!(voxels, labels.iter().filter(|&&v| v != 0.0).count());
}
