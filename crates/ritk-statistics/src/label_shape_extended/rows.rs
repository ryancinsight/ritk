//! One label's voxels as sorted runs per row, and the run-length shape
//! kernels on them.
//!
//! Every attribute is computed from the runs alone: moments as exact integer
//! sums in closed form per run, Crofton intercepts as interval overlaps with
//! the runs of the neighbouring row, and the Feret candidates from the row
//! ends, so no dense label grid is read or allocated.

use std::ops::Range;

use super::CROFTON_DIRECTIONS;
use crate::StatisticsError;

/// Voxels `start..end` along x of row `row = z·Y + y`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    row: usize,
    start: usize,
    end: usize,
}

/// Integer moment sums of one label's voxel coordinates `(z, y, x)`:
/// `count = N`, `first = [Σz, Σy, Σx]` and
/// `second = [Σz², Σy², Σx², Σzy, Σzx, Σyx]`.
#[derive(Debug, Default)]
pub(super) struct MomentSums {
    pub(super) count: u128,
    pub(super) first: [u128; 3],
    pub(super) second: [u128; 6],
}

/// `Σ_{x<k} x² = (k − 1)·k·(2k − 1) / 6`.
fn squares_below(k: usize) -> u128 {
    let k = k as u128;
    match k {
        0 => 0,
        _ => (k - 1) * k * (2 * k - 1) / 6,
    }
}

/// One label's voxels: spans sorted by `(row, start)`, disjoint and merged
/// where they touch, so each span is a maximal run of its row.
#[derive(Debug)]
pub(super) struct Rows {
    dims: [usize; 3],
    spans: Vec<Span>,
}

impl Rows {
    /// Normalise disjoint flat `runs` on a `[Z, Y, X]` grid: split at row
    /// ends, sort, and merge touching spans.
    ///
    /// # Errors
    /// [`StatisticsError::GridTooLarge`] if `Z·Y·X` overflows `usize`, and
    /// [`StatisticsError::RunOutOfBounds`] if a non-empty run ends past the
    /// grid's last voxel.
    pub(super) fn new(
        runs: impl IntoIterator<Item = Range<usize>>,
        dims: [usize; 3],
    ) -> Result<Self, StatisticsError> {
        let width = dims[2].max(1);
        let voxels = dims
            .iter()
            .try_fold(1_usize, |product, &n| product.checked_mul(n))
            .ok_or(StatisticsError::GridTooLarge { dims })?;
        let mut spans = Vec::new();
        for mut run in runs.into_iter().filter(|run| !run.is_empty()) {
            if run.end > voxels {
                return Err(StatisticsError::RunOutOfBounds {
                    start: run.start,
                    end: run.end,
                    len: voxels,
                });
            }
            while run.start < run.end {
                let row = run.start / width;
                let start = run.start % width;
                let end = (start + run.end - run.start).min(width);
                spans.push(Span { row, start, end });
                run.start += end - start;
            }
        }
        if !spans.is_sorted_by_key(|span| (span.row, span.start)) {
            spans.sort_unstable_by_key(|span| (span.row, span.start));
        }
        spans.dedup_by(|next, last| {
            let touches = next.row == last.row && next.start <= last.end;
            if touches {
                last.end = last.end.max(next.end);
            }
            touches
        });
        Ok(Self { dims, spans })
    }

    /// Number of voxels.
    pub(super) fn count(&self) -> usize {
        self.spans.iter().map(|span| span.end - span.start).sum()
    }

    /// `(z, y)` of a row index.
    fn coordinates(&self, row: usize) -> (i64, i64) {
        let height = self.dims[1].max(1);
        ((row / height) as i64, (row % height) as i64)
    }

    /// Spans of row `(z, y)`; none outside the grid.
    fn row(&self, z: i64, y: i64) -> &[Span] {
        let inside = |c: i64, n: usize| c >= 0 && (c as usize) < n;
        if !inside(z, self.dims[0]) || !inside(y, self.dims[1]) {
            return &[];
        }
        let row = z as usize * self.dims[1] + y as usize;
        let first = self.spans.partition_point(|span| span.row < row);
        let rest = &self.spans[first..];
        &rest[..rest.partition_point(|span| span.row == row)]
    }

    /// Voxels of x-range `[a, b)` that row `(z, y)` holds (outside = none).
    fn covered(&self, z: i64, y: i64, a: i64, b: i64) -> usize {
        let spans = self.row(z, y);
        let first = spans.partition_point(|span| (span.end as i64) <= a);
        spans[first..]
            .iter()
            .take_while(|span| (span.start as i64) < b)
            .map(|span| (b.min(span.end as i64) - a.max(span.start as i64)) as usize)
            .sum()
    }

    /// Exact integer moment sums of the voxel coordinates. Along a span z
    /// and y are constant and `Σ x`, `Σ x²` over `start..end` have closed
    /// forms, so no voxel is visited.
    pub(super) fn moment_sums(&self) -> MomentSums {
        let mut sums = MomentSums::default();
        for span in &self.spans {
            let (z, y) = self.coordinates(span.row);
            let (z, y) = (z as u128, y as u128);
            let length = (span.end - span.start) as u128;
            // Σ_{x=start}^{end-1} x = (start + end − 1)·length / 2.
            let sum_x = (span.start + span.end - 1) as u128 * length / 2;
            let sum_x2 = squares_below(span.end) - squares_below(span.start);
            sums.count += length;
            sums.first[0] += z * length;
            sums.first[1] += y * length;
            sums.first[2] += sum_x;
            let second = [
                z * z * length,
                y * y * length,
                sum_x2,
                z * y * length,
                z * sum_x,
                y * sum_x,
            ];
            for (total, term) in sums.second.iter_mut().zip(second) {
                *total += term;
            }
        }
        sums
    }

    /// Crofton intercept counts `I_o = Σ_v ([v+o ∉ V] + [v−o ∉ V])` for the
    /// 13 directions of `CROFTON_DIRECTIONS` (outside the grid ∉ V).
    pub(super) fn crofton_intercepts(&self) -> [u64; 13] {
        let mut intercepts = [0_u64; 13];
        for span in &self.spans {
            let (z, y) = self.coordinates(span.row);
            let (a, b) = (span.start as i64, span.end as i64);
            let length = (b - a) as u64;
            for (count, &(oz, oy, ox, _)) in intercepts.iter_mut().zip(&CROFTON_DIRECTIONS) {
                let forward = self.covered(z + oz, y + oy, a + ox, b + ox) as u64;
                let backward = self.covered(z - oz, y - oy, a - ox, b - ox) as u64;
                *count += 2 * length - forward - backward;
            }
        }
        intercepts
    }

    /// Voxels that can be vertices of the object's convex hull, as
    /// `[z, y, x]` voxel coordinates: per z-slice, the vertices of the 2-D
    /// hull of each row's first and last voxel.
    ///
    /// Exact for the Feret diameter (ITK `ComputeFeretDiameter` scans every
    /// pair of border voxel centres): the farthest pair of a finite set is a
    /// pair of its extreme points, a voxel strictly inside its row's or its
    /// slice's hull is a convex combination of other voxels and so not
    /// extreme, and the positive diagonal spacing is linear, so it maps the
    /// extreme points in index space to those in physical space. Every
    /// candidate is a border voxel, so the maximum over the candidates is
    /// the maximum over the border.
    pub(super) fn hull_candidates(&self) -> Vec<[usize; 3]> {
        let height = self.dims[1].max(1);
        let mut candidates = Vec::new();
        let (mut ends, mut hull) = (Vec::new(), Vec::new());
        let mut rest = self.spans.as_slice();
        while let Some(first) = rest.first() {
            let z = first.row / height;
            let slice_length = rest.partition_point(|span| span.row / height == z);
            let (slice, tail) = rest.split_at(slice_length);
            rest = tail;
            ends.clear();
            for row in slice.chunk_by(|a, b| a.row == b.row) {
                let y = (row[0].row % height) as i64;
                let (low, high) = (row[0].start, row[row.len() - 1].end - 1);
                ends.push((y, low as i64));
                if high > low {
                    ends.push((y, high as i64));
                }
            }
            convex_hull(&ends, &mut hull);
            candidates.extend(hull.iter().map(|&(y, x)| [z, y as usize, x as usize]));
        }
        candidates
    }
}

/// Vertices of the convex hull of `points`, sorted by `(y, x)` and distinct,
/// into `hull` (Andrew's monotone chain; collinear points dropped, exact in
/// integers).
fn convex_hull(points: &[(i64, i64)], hull: &mut Vec<(i64, i64)>) {
    hull.clear();
    if points.len() < 3 {
        hull.extend_from_slice(points);
        return;
    }
    half_hull(points.iter().copied(), hull);
    half_hull(points.iter().rev().copied(), hull);
}

/// Append one monotone chain of `points` to `hull`, without its last point,
/// which starts the other chain.
fn half_hull(points: impl Iterator<Item = (i64, i64)>, hull: &mut Vec<(i64, i64)>) {
    let start = hull.len();
    for point in points {
        while let [.., o, a] = hull[start..] {
            let cross = i128::from(a.0 - o.0) * i128::from(point.1 - o.1)
                - i128::from(a.1 - o.1) * i128::from(point.0 - o.0);
            if cross > 0 {
                break;
            }
            hull.pop();
        }
        hull.push(point);
    }
    hull.pop();
}
