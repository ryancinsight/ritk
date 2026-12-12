//! Boundary cases for SLIC component sizes.
use ritk_segmentation::clustering::slic::connectivity::enforce_connectivity;
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn slic_joins_the_last_pair_only_above_half_the_volume() {
    let _trace = trace();
    let _scope = info_span!("slic", levels = 11).entered();
    let arrange = info_span!("arrange").entered();
    // Interpret binary voxel addresses as ternary numerals. After k passes
    // each block of 2^k voxels differs from its sibling in mean by 3^k.
    // A carry at any other boundary raises the gap to at least 2 * 3^k.
    // Thus exactly one level merges in each pass. All sums are exact.
    let mut values = vec![0.0];
    let mut place = 1.0;
    for _ in 0..11 {
        for i in 0..values.len() {
            values.push(values[i] + place);
        }
        place *= 3.0;
    }
    let half = values.len() / 2;
    drop(arrange);
    for minimum in [half, half + 1, values.len(), usize::MAX] {
        let mut labels: Vec<u32> = (0..2048).collect();
        let act = info_span!("act", minimum).entered();
        enforce_connectivity(&mut labels, &[1, values.len()], 2, &values, minimum);
        let mut repeated = labels.clone();
        enforce_connectivity(&mut repeated, &[1, values.len()], 2, &values, minimum);
        drop(act);
        let _assert = info_span!("assert").entered();
        assert!(labels[..half].iter().all(|&label| label == 0));
        assert!(labels[half..]
            .iter()
            .all(|&label| label == u32::from(minimum == half)));
        assert_eq!(labels, repeated);
    }
}

fn check_line(labels: &[u32], values: &[f32], minimum: usize, expected: &[u32]) {
    let _trace = trace();
    let _scope = info_span!("slic", minimum).entered();
    let mut out = info_span!("arrange").in_scope(|| labels.to_vec());
    info_span!("act").in_scope(|| {
        enforce_connectivity(&mut out, &[1, labels.len()], 2, values, minimum);
    });
    info_span!("assert").in_scope(|| assert_eq!(out, expected));
}

#[test]
fn small_fragment_joins_closest_neighbour_over_whole_boundary() {
    check_line(&[7, 7], &[1., 2.], 3, &[0, 0]);
    // The first boundary touches 0. The opposite boundary touches 9.
    check_line(
        &[0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2],
        &[0., 0., 0., 0., 9., 9., 9., 9., 9., 9., 9., 9.],
        3,
        &[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    );
    let m = f32::MAX;
    check_line(&[0, 0, 1, 2, 2], &[-m, -m, m, m, m], 2, &[0, 0, 1, 1, 1]);
}

#[test]
fn large_neighbours_are_preferred_over_small_ones() {
    // Both middle fragments touch a large neighbour at pass start.
    check_line(
        &[0, 0, 0, 0, 1, 2, 2, 3, 3, 3, 3],
        &[0., 0., 0., 0., 5., 5., 5., 100., 100., 100., 100.],
        3,
        &[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    );
}

#[test]
fn chains_of_small_fragments_reach_min_size() {
    // All candidate distances tie. Each interior voxel links left.
    check_line(
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0., 1., 2., 3., 4., 5., 6., 7.],
        4,
        &[0; 8],
    );
}

#[test]
fn all_small_components_do_not_collapse_into_one_region() {
    let _trace = trace();
    let _scope = info_span!("slic_grid").entered();
    let arrange = info_span!("arrange").entered();
    // Partition a 12 × 12 image into 2 × 2 fragments.
    let mut labels: Vec<u32> = (0..144).map(|i| (i / 24) * 6 + (i % 12) / 2).collect();
    let values: Vec<_> = (0..144u8).map(|i| f32::from(i % 7)).collect();
    drop(arrange);
    info_span!("act").in_scope(|| enforce_connectivity(&mut labels, &[12, 12], 2, &values, 5));
    let _assert = info_span!("assert").entered();
    let mut sizes = std::collections::BTreeMap::new();
    for label in labels {
        *sizes.entry(label).or_insert(0) += 1;
    }
    assert!(sizes.values().all(|&s| s >= 5));
    assert!(sizes.len() > 4);
}
