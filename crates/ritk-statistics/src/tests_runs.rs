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
