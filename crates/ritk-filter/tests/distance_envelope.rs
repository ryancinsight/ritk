//! Public regressions for physical nearest-site selection (RITK #1535).
use coeus_core::SequentialBackend;
use ritk_filter::distance::{
    DistanceMeasure, DistanceTransformImageFilter, SignedMaurerDistanceMapImageFilter,
};
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use tracing::info_span;
use tracing_subscriber::fmt::format::FmtSpan;

type Index = [usize; 3];
type Volume = Image<f32, SequentialBackend, 3>;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

fn mask(dims: Index, spacing: [f64; 3], sites: &[Index]) -> Volume {
    let mut data = vec![0.5; dims.iter().product()];
    for &[z, y, x] in sites {
        data[(z * dims[1] + y) * dims[2] + x] = 0.5_f32.next_up();
    }
    Image::from_flat(
        data,
        dims,
        Point::new([2.0, -3.0, 7.0]),
        Spacing::new(spacing),
        Direction::identity(),
    )
    .expect("a calibrated binary classification at the strict threshold")
}

// Enumerate physical displacements directly, with no partial minima or
// separators. Round only the requested measure to the image storage type.
fn check(dims: Index, spacing: [f64; 3], sites: &[Index]) {
    let image =
        info_span!("arrange", ?dims, ?spacing, ?sites).in_scope(|| mask(dims, spacing, sites));
    for measure in [DistanceMeasure::Euclidean, DistanceMeasure::Squared] {
        let filter = DistanceTransformImageFilter::new().with_measure(measure);
        let outputs = info_span!("act", ?measure).in_scope(|| {
            [
                filter
                    .apply_native(&image, &SequentialBackend)
                    .expect("native transform"),
                filter.apply(&image).expect("generic transform"),
            ]
        });
        info_span!("assert", ?measure, ?spacing, ?dims, ?sites).in_scope(|| {
            for output in outputs {
                assert_eq!(output.shape(), dims);
                assert_eq!(output.spacing(), image.spacing());
                assert_eq!(output.origin(), image.origin());
                for (i, &value) in output.data_slice().expect("CPU result").iter().enumerate() {
                    let p = [i / dims[2] / dims[1], i / dims[2] % dims[1], i % dims[2]];
                    let min = sites
                        .iter()
                        .map(|site| {
                            (0..3)
                                .map(|a| {
                                    let delta = p[a].abs_diff(site[a]) as f64 * spacing[a];
                                    delta * delta
                                })
                                .sum::<f64>()
                        })
                        .fold(f64::INFINITY, f64::min);
                    let (expected, limit) = match measure {
                        DistanceMeasure::Euclidean => (min.sqrt(), 5.0),
                        DistanceMeasure::Squared => (min, 25.0),
                    };
                    assert_eq!(value, expected as f32, "voxel {p:?}");
                    assert_eq!(value <= limit, min <= 25.0, "5 mm expansion at {p:?}");
                }
            }
        });
    }
}

#[test]
fn coincident_starts_do_not_displace_the_nearest_site() {
    let _trace = trace();
    // At the origin the three squared distances in hundredths of mm²
    // are 1521, 2529 and 2601. Only the first site is within 5 mm.
    let sites = [[0, 0, 13], [0, 16, 5], [0, 17, 0]];
    for axes in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let permute = |v: Index| axes.map(|a| v[a]);
        let step = 0.3_f64;
        for y in [step, step.next_down(), step.next_up()] {
            check(
                permute([1, 18, 14]),
                axes.map(|a| [1.0, y, step][a]),
                &sites.map(permute),
            );
        }
    }
}

#[test]
fn every_nonempty_cube_mask_matches_the_anisotropic_metric() {
    let _trace = trace();
    for bits in 1..=255 {
        let sites: Vec<_> = (0..8)
            .filter(|i| bits & (1 << i) != 0)
            .map(|i| [i / 4, i / 2 % 2, i % 2])
            .collect();
        // The two longer legs also exercise exact membership at 5 mm.
        check([2; 3], [0.125, 3.0, 4.0], &sites);
    }
}

#[test]
fn physical_distances_are_not_capped_by_empty_scanlines() {
    let _trace = trace();
    check([1, 2, 2], [1.0, 1.0, 2.0_f64.powi(50)], &[[0, 0, 0]]);
    for step in [f64::MAX, f64::from_bits(1)] {
        check([1, 2, 3], [1.0, step, 1.0], &[[0, 0, 0], [0, 1, 2]]);
    }
}

#[test]
fn maurer_without_a_border_matches_the_finite_itk_initial_distance() {
    let _trace = trace();
    // Independent SimpleITK 2.5.8 outputs for uniform 14 × 18 × 1 masks.
    for inside in [false, true] {
        let image = info_span!("arrange", inside).in_scope(|| {
            Volume::from_flat(
                vec![if inside { 1.0 } else { 0.0 }; 252],
                [1, 18, 14],
                Point::origin(),
                Spacing::new([1.0, 0.3, 0.3]),
                Direction::identity(),
            )
            .expect("uniform volume")
        });
        for positive in [true, false] {
            for squared in [true, false] {
                let filter = SignedMaurerDistanceMapImageFilter {
                    inside_is_positive: positive,
                    squared_distance: squared,
                    ..Default::default()
                };
                let map = info_span!("act", positive, squared).in_scope(|| {
                    filter
                        .apply_native(&image, &SequentialBackend)
                        .expect("Maurer")
                });
                info_span!("assert", inside, positive, squared).in_scope(|| {
                    let expected = if squared {
                        f32::MAX
                    } else if inside == positive {
                        f32::MAX.sqrt()
                    } else {
                        -f32::MAX.sqrt()
                    };
                    assert_eq!(map.data_slice().expect("CPU result"), &[expected; 252]);
                });
            }
        }
    }
}

#[test]
fn a_rounded_crossing_cannot_change_a_storage_tie() {
    let _trace = trace();
    // Halfway between 1 and its successor in the output format. The
    // physical distances straddle that tie even when the intersection
    // rounds to the integer sample. Shift and reflect the competing sites.
    let half = 1.0 + 2.0_f64.powi(-24);
    for y in [3, 4] {
        for step in [half.next_up(), half.next_down(), half] {
            for dx in [0, 1] {
                check(
                    [1, y + 1, 2],
                    [1.0, step, half],
                    &[[0, y - 1, dx], [0, y, 1 - dx]],
                );
            }
        }
    }
}

#[test]
fn physical_columns_remain_aligned_across_task_boundaries() {
    let _trace = trace();
    // A Z-column reads and writes 17 costs. Force full groups and a
    // partial final group, with nonuniform sites in all three dimensions.
    let dims = [17, 19, 23];
    let group = moirai::units_per_task(2 * dims[0] * size_of::<f64>());
    assert!(dims[1] * dims[2] > group);
    assert!(!(dims[1] * dims[2]).is_multiple_of(group));
    check(
        dims,
        [1.25, 0.5, 0.125],
        &[[0, 18, 0], [4, 1, 22], [8, 12, 7], [13, 16, 5], [16, 0, 17]],
    );
}
