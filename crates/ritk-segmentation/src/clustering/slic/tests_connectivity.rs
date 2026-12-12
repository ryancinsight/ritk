//! Merge-target and convergence tests for [`enforce_connectivity`] (#1194).

use super::enforce_connectivity;

fn run(labels: &[u32], intensities: &[f32], min_size: usize) -> Vec<u32> {
    let mut out = labels.to_vec();
    let shape = [1, labels.len()];
    enforce_connectivity(&mut out, &shape, 2, intensities, min_size);
    out
}

/// A small fragment joins the neighbour with the closest mean intensity over
/// its whole boundary. The old scan stopped at the first boundary voxel in
/// raster order and merged `s` (mean 9) into `A` (mean 0) instead of `B`
/// (mean 9).
#[test]
fn small_fragment_joins_closest_neighbour_over_whole_boundary() {
    // A A A A s s B B B B B B
    let labels = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2];
    let intensities = [0.0, 0.0, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0];
    assert_eq!(
        run(&labels, &intensities, 3),
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    );
}

/// A neighbour of at least `min_size` voxels is preferred over a closer
/// small neighbour ("nearest large neighbour"). Targets are chosen from the
/// sizes at the start of the pass, so `t` joins the large `B` it touches
/// rather than following `s` into `A`.
#[test]
fn large_neighbours_are_preferred_over_small_ones() {
    // A A A A s t t B B B B; s and t are both below min_size 3.
    let labels = [0, 0, 0, 0, 1, 2, 2, 3, 3, 3, 3];
    let intensities = [
        0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 100.0, 100.0, 100.0, 100.0,
    ];
    assert_eq!(
        run(&labels, &intensities, 3),
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    );
}

/// When every component is small, merges are not chained into one region:
/// each 2×2 block joins a neighbour once per pass, and the blocks end up in
/// many regions of at least `min_size` voxels.
#[test]
fn all_small_components_do_not_collapse_into_one_region() {
    let (h, w) = (12usize, 12usize);
    let labels: Vec<u32> = (0..h * w)
        .map(|i| u32::try_from((i / w / 2) * (w / 2) + (i % w) / 2).expect("small fixture"))
        .collect();
    let intensities: Vec<f32> = (0..h * w)
        .map(|i| f32::from(u8::try_from(i % 7).expect("< 7")))
        .collect();
    let mut out = labels.clone();
    enforce_connectivity(&mut out, &[h, w], 2, &intensities, 5);
    let mut sizes = std::collections::BTreeMap::new();
    for &l in &out {
        *sizes.entry(l).or_insert(0usize) += 1;
    }
    assert!(sizes.values().all(|&s| s >= 5), "sizes {sizes:?}");
    assert!(
        sizes.len() > 4,
        "blocks collapsed into {} regions",
        sizes.len()
    );
}

/// Small fragments with only small neighbours still merge, so the result
/// has no component below `min_size` once enough passes have run.
#[test]
fn chains_of_small_fragments_reach_min_size() {
    let labels = [0, 1, 2, 3, 4, 5, 6, 7];
    let intensities = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let out = run(&labels, &intensities, 4);
    let mut sizes = std::collections::BTreeMap::new();
    for &l in &out {
        *sizes.entry(l).or_insert(0usize) += 1;
    }
    assert!(sizes.values().all(|&s| s >= 4), "sizes {sizes:?}");
}
