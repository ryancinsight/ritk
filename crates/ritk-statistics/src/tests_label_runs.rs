//! The run-length label kernels equal per-voxel evaluations of their
//! definitions (the module docs of `label_shape_extended` and
//! `label_statistics`) on pseudo-random label volumes, and give the image
//! path's result for the same voxels in any run order.

use std::ops::Range;

use aequitas::systems::si::quantities::{Area, Length};
use aequitas::systems::si::units::{Millimeter, SquareMillimeter};
use ritk_spatial::{symmetric_eigen_3x3, Spacing};

use crate::label_shape_extended::CROFTON_DIRECTIONS;
use crate::{
    compute_label_intensity_statistics_from_slices,
    compute_label_shape_statistics_extended_from_slices, label_intensity_statistics_of_runs,
    label_shape_statistics_extended_of_runs, StatisticsError,
};

const DIMS: [usize; 3] = [5, 6, 7];
const SPACING: [f64; 3] = [0.7, 1.3, 0.9];

/// Labels 0–3 in blobs (plus a 2.5 that truncates to 2), from a fixed LCG.
fn volume(seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as u32
    };
    let n = DIMS.iter().product();
    let mut values = vec![0.0_f32; n];
    for value in &mut values {
        *value = match next() % 10 {
            0..=3 => 0.0,
            4..=6 => 1.0,
            7 => 2.0,
            8 => 2.5,
            _ => 3.0,
        };
    }
    values
}

fn coordinates(i: usize) -> [i64; 3] {
    let x = i % DIMS[2];
    let y = (i / DIMS[2]) % DIMS[1];
    [(i / (DIMS[1] * DIMS[2])) as i64, y as i64, x as i64]
}

fn member(values: &[f32], label: u32, [z, y, x]: [i64; 3]) -> bool {
    let inside = |c: i64, n: usize| c >= 0 && (c as usize) < n;
    inside(z, DIMS[0])
        && inside(y, DIMS[1])
        && inside(x, DIMS[2])
        && values[(z as usize * DIMS[1] + y as usize) * DIMS[2] + x as usize] as u32 == label
}

/// Count, centroid, central moments, Crofton perimeter and Feret diameter of
/// `label`, voxel by voxel.
fn oracle(values: &[f32], label: u32) -> (usize, [f64; 3], [f64; 6], f64, f64) {
    let voxels: Vec<[i64; 3]> = (0..values.len())
        .filter(|&i| values[i] as u32 == label)
        .map(coordinates)
        .collect();
    let n = voxels.len() as f64;
    let centroid: [f64; 3] =
        std::array::from_fn(|a| voxels.iter().map(|v| v[a]).sum::<i64>() as f64 / n);
    let mut moments = [0.0; 6];
    for v in &voxels {
        let p: [f64; 3] = std::array::from_fn(|a| (v[a] as f64 - centroid[a]) * SPACING[a]);
        let products = [
            p[0] * p[0],
            p[1] * p[1],
            p[2] * p[2],
            p[0] * p[1],
            p[0] * p[2],
            p[1] * p[2],
        ];
        for (m, product) in moments.iter_mut().zip(products) {
            *m += product / n;
        }
    }
    let [sz, sy, sx] = SPACING;
    let mut perimeter = 0.0;
    for &(oz, oy, ox, w) in &CROFTON_DIRECTIONS {
        let outside = |s: i64| {
            voxels
                .iter()
                .filter(|v| !member(values, label, [v[0] + s * oz, v[1] + s * oy, v[2] + s * ox]))
                .count()
        };
        let d =
            ((ox as f64 * sx).powi(2) + (oy as f64 * sy).powi(2) + (oz as f64 * sz).powi(2)).sqrt();
        perimeter += (outside(1) + outside(-1)) as f64 * w / d;
    }
    let boundary: Vec<[f64; 3]> = voxels
        .iter()
        .filter(|v| {
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]].iter().any(|o| {
                [1, -1]
                    .iter()
                    .any(|s| !member(values, label, std::array::from_fn(|a| v[a] + s * o[a])))
            })
        })
        .map(|v| std::array::from_fn(|a| v[a] as f64 * SPACING[a]))
        .collect();
    let feret_sq = boundary
        .iter()
        .flat_map(|a| {
            boundary
                .iter()
                .map(move |b| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum())
        })
        .fold(0.0_f64, f64::max);
    let perimeter = 2.0 * sz * sy * sx * perimeter;
    (voxels.len(), centroid, moments, perimeter, feret_sq.sqrt())
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn shape_kernel_matches_the_per_voxel_definitions() {
    let spacing = Spacing::new(SPACING);
    for seed in 1..6 {
        let values = volume(seed);
        let stats = compute_label_shape_statistics_extended_from_slices(&values, DIMS, &spacing);
        assert_eq!(stats.iter().map(|s| s.label).collect::<Vec<_>>(), [1, 2, 3]);
        for s in &stats {
            let (count, centroid, moments, perimeter, feret) = oracle(&values, s.label);
            assert_eq!(s.count, count);
            assert_eq!(s.centroid.to_array(), centroid, "label {}", s.label);
            assert_eq!(s.perimeter, Area::from_unit::<SquareMillimeter>(perimeter));
            // Exact: the same boundary set and pairwise maximum.
            assert_eq!(s.feret_diameter, Length::from_unit::<Millimeter>(feret));
            let [m00, m11, m22, m01, m02, m12] = moments;
            let expected =
                symmetric_eigen_3x3([[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]]).values;
            for (moment, expected) in s.principal_moments.iter().zip(expected) {
                let moment = moment.in_unit::<SquareMillimeter>();
                assert!(
                    close(moment, expected),
                    "seed {seed}: {moment} vs {expected}"
                );
            }
        }
    }
}

/// Flat runs of `label` split into single voxels and reversed: disjoint,
/// unordered and touching, which the kernels must normalise.
fn scrambled_runs(values: &[f32], label: u32) -> Vec<Range<usize>> {
    (0..values.len())
        .rev()
        .filter(|&i| values[i] as u32 == label)
        .map(|i| i..i + 1)
        .collect()
}

#[test]
fn shape_runs_kernel_equals_the_image_path_in_any_run_order() {
    let spacing = Spacing::new(SPACING);
    let values = volume(7);
    for shape in compute_label_shape_statistics_extended_from_slices(&values, DIMS, &spacing) {
        let runs = scrambled_runs(&values, shape.label);
        let from_runs = label_shape_statistics_extended_of_runs(shape.label, runs, DIMS, &spacing)
            .ok()
            .flatten()
            .unwrap_or_else(|| unreachable!("label {} has voxels", shape.label));
        assert_eq!(from_runs.count, shape.count);
        assert_eq!(from_runs.perimeter, shape.perimeter);
        assert_eq!(from_runs.feret_diameter, shape.feret_diameter);
        assert_eq!(from_runs.centroid, shape.centroid);
        for (a, b) in from_runs
            .principal_moments
            .iter()
            .zip(&shape.principal_moments)
        {
            let (a, b) = (
                a.in_unit::<SquareMillimeter>(),
                b.in_unit::<SquareMillimeter>(),
            );
            assert!(close(a, b), "label {}: {a} vs {b}", shape.label);
        }
    }
}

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
            Ok(Some(s))
        );
    }
    assert_eq!(
        label_intensity_statistics_of_runs(1, std::iter::once(3..3), &intensity, 0),
        Ok(None)
    );
    assert_eq!(
        label_intensity_statistics_of_runs(1, [0..2, 5..intensity.len() + 1], &intensity, 0),
        Err(StatisticsError::RunOutOfBounds {
            start: 5,
            end: intensity.len() + 1,
            len: intensity.len(),
        })
    );
}

/// A run that crosses a row end continues on the next row; no runs, no entry.
#[test]
fn a_run_across_rows_is_split_at_the_row_end() {
    let dims = [5, 6, 7];
    let spacing = Spacing::new([1.0, 1.0, 1.0]);
    let whole = label_shape_statistics_extended_of_runs(4, std::iter::once(5..9), dims, &spacing);
    let split = label_shape_statistics_extended_of_runs(4, [5..7, 7..9], dims, &spacing);
    assert_eq!(whole, split);
    assert_eq!(whole.map(|s| s.map(|s| s.count)), Ok(Some(4)));
    assert_eq!(
        label_shape_statistics_extended_of_runs(1, [], dims, &spacing),
        Ok(None)
    );
}

/// A run past the grid's last voxel, or a grid whose voxel count overflows
/// `usize`, is an error rather than a voxel of a row that does not exist.
#[test]
fn a_run_past_the_grid_is_an_error() {
    let spacing = Spacing::new([1.0, 1.0, 1.0]);
    assert_eq!(
        label_shape_statistics_extended_of_runs(1, [0..1, 205..212], [5, 6, 7], &spacing),
        Err(StatisticsError::RunOutOfBounds {
            start: 205,
            end: 212,
            len: 210,
        })
    );
    let dims = [1 << 22, 1 << 22, 1 << 22];
    assert_eq!(
        label_shape_statistics_extended_of_runs(1, std::iter::once(0..1), dims, &spacing),
        Err(StatisticsError::GridTooLarge { dims })
    );
}

/// A voxel-membership predicate on `[z, y, x]`.
type Member<'a> = Box<dyn Fn([usize; 3]) -> bool + 'a>;

/// Feret diameter over the hull candidates equals the maximum over every
/// voxel pair, bit for bit, on convex, hollow, disjoint, checkered and thin
/// shapes with anisotropic spacing.
#[test]
fn feret_from_hull_candidates_equals_all_pairs() {
    let dims = [13, 15, 17];
    let spacing = [0.7, 1.3, 0.9];
    let centre = |a: usize| (dims[a] as f64 - 1.0) / 2.0;
    let radius2 = |[z, y, x]: [usize; 3], scale: [f64; 3]| -> f64 {
        [z, y, x]
            .iter()
            .enumerate()
            .map(|(a, &c)| ((c as f64 - centre(a)) / scale[a]).powi(2))
            .sum()
    };
    let members: Vec<(&str, Member<'_>)> = vec![
        (
            "ball",
            Box::new(move |v| radius2(v, [6.0, 7.0, 8.0]) <= 1.0),
        ),
        (
            "hollow ellipsoid",
            Box::new(move |v| (0.6..=1.0).contains(&radius2(v, [6.0, 5.0, 8.0]))),
        ),
        (
            "two cubes",
            Box::new(|[z, y, x]| (z < 3 && y < 3 && x < 3) || (z > 9 && y > 11 && x > 13)),
        ),
        (
            "checkerboard",
            Box::new(|[z, y, x]| (z + y + x) % 2 == 0 && x > 3),
        ),
        ("diagonal line", Box::new(|[z, y, x]| z == y && y + 2 == x)),
        (
            "tilted slab",
            Box::new(|[z, y, x]| (y + x).abs_diff(2 * z + 4) <= 1),
        ),
    ];
    for (name, member) in &members {
        let voxels: Vec<[usize; 3]> = (0..dims[0])
            .flat_map(|z| (0..dims[1]).flat_map(move |y| (0..dims[2]).map(move |x| [z, y, x])))
            .filter(|&v| member(v))
            .collect();
        let points: Vec<[f64; 3]> = voxels
            .iter()
            .map(|v| std::array::from_fn(|a| v[a] as f64 * spacing[a]))
            .collect();
        let mut all_pairs = 0.0_f64;
        for (i, a) in points.iter().enumerate() {
            for b in &points[i + 1..] {
                let (dz, dy, dx) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                all_pairs = all_pairs.max(dz * dz + dy * dy + dx * dx);
            }
        }
        let runs = voxels.iter().map(|&[z, y, x]| {
            let i = (z * dims[1] + y) * dims[2] + x;
            i..i + 1
        });
        let s = label_shape_statistics_extended_of_runs(1, runs, dims, &Spacing::new(spacing))
            .ok()
            .flatten()
            .unwrap_or_else(|| unreachable!("{name} has voxels"));
        assert_eq!(
            s.feret_diameter,
            Length::from_unit::<Millimeter>(all_pairs.sqrt()),
            "{name}"
        );
    }
}
