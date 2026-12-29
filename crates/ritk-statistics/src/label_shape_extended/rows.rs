//! One label's voxels as sorted runs per row, and the run-length shape
//! kernels on them.
//!
//! Every attribute is computed from the runs alone: moments as exact integer
//! sums in closed form per run, Crofton intercepts as interval overlaps with
//! the runs of the neighbouring row, and the Feret candidates from the row
//! ends, so no dense label grid is read or allocated.

use std::ops::Range;

use super::moments::{MomentScalar, MomentSums};
use super::CROFTON_DIRECTIONS;
use crate::StatisticsError;

/// Voxels `start..end` along x of row `row = z·Y + y`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    row: usize,
    start: usize,
    end: usize,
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

    /// Spans of row `(z, y)`, none outside the grid, found by moving
    /// `cursor` forward: callers ask for ascending rows, so over one sweep
    /// each cursor passes each span once instead of a binary search over
    /// every span per lookup.
    fn row_from(&self, cursor: &mut usize, z: i64, y: i64) -> &[Span] {
        let inside = |c: i64, n: usize| c >= 0 && (c as usize) < n;
        if !inside(z, self.dims[0]) || !inside(y, self.dims[1]) {
            return &[];
        }
        let row = z as usize * self.dims[1] + y as usize;
        let rest = &self.spans[*cursor..];
        let skip = rest.iter().take_while(|span| span.row < row).count();
        *cursor += skip;
        let rest = &rest[skip..];
        &rest[..rest.iter().take_while(|span| span.row == row).count()]
    }

    /// Low corner `[z, y, x]` of the voxels' bounding box (zeros when empty).
    fn low_corner(&self) -> [usize; 3] {
        let height = self.dims[1].max(1);
        let z = self.spans.first().map_or(0, |span| span.row / height);
        let y = self.spans.iter().map(|span| span.row % height).min();
        let x = self.spans.iter().map(|span| span.start).min();
        [z, y.unwrap_or(0), x.unwrap_or(0)]
    }

    /// Moment sums of the voxel coordinates relative to the bounding box's
    /// low corner, so their size follows the object's extent, not its place
    /// on the grid. Along a span z and y are constant, and for a span of
    /// length `L` from `s`, `Σx = L·s + Σ_{i<L} i` and
    /// `Σx² = L·s² + 2s·Σ_{i<L} i + Σ_{i<L} i²`, so no voxel is visited.
    /// `None` when a sum overflows `T` (only `u128`, on objects far larger
    /// than memory).
    pub(super) fn moment_sums<T: MomentScalar>(&self) -> Option<MomentSums<T>> {
        let origin = self.low_corner();
        let height = self.dims[1].max(1);
        let mut sums = MomentSums::<T> {
            origin,
            ..MomentSums::default()
        };
        for span in &self.spans {
            let (z, y) = (span.row / height - origin[0], span.row % height - origin[1]);
            let [z, y, s] = [z, y, span.start - origin[2]].map(T::of);
            let length = span.end - span.start;
            let (indices, squares) = T::index_sums(length)?;
            let length = T::of(length);
            let sum_x = s.mul(length)?.add(indices)?;
            let sum_x2 = s
                .mul(s)?
                .mul(length)?
                .add(T::of(2).mul(s)?.mul(indices)?)?
                .add(squares)?;
            let terms = [
                length,
                z.mul(length)?,
                y.mul(length)?,
                sum_x,
                z.mul(z)?.mul(length)?,
                y.mul(y)?.mul(length)?,
                sum_x2,
                z.mul(y)?.mul(length)?,
                z.mul(sum_x)?,
                y.mul(sum_x)?,
            ];
            let totals = std::iter::once(&mut sums.count)
                .chain(&mut sums.first)
                .chain(&mut sums.second);
            for (total, term) in totals.zip(terms) {
                *total = total.add(term)?;
            }
        }
        Some(sums)
    }

    /// Crofton intercept counts `I_o = Σ_v ([v+o ∉ V] + [v−o ∉ V])` for the
    /// 13 directions of `CROFTON_DIRECTIONS` (outside the grid ∉ V), in one
    /// sweep over the rows: the nine neighbouring rows `(z + dz, y + dy)`,
    /// `dz, dy ∈ {−1, 0, 1}`, ascend with the row, so each is found by its
    /// own forward cursor in O(1) amortised.
    pub(super) fn crofton_intercepts(&self) -> [u64; 13] {
        let mut intercepts = [0_u64; 13];
        let mut cursors = [0_usize; 9];
        let slot = |dz: i64, dy: i64| ((dz + 1) * 3 + dy + 1) as usize;
        for row in self.spans.chunk_by(|a, b| a.row == b.row) {
            let (z, y) = self.coordinates(row[0].row);
            let neighbours: [&[Span]; 9] = std::array::from_fn(|k| {
                let (dz, dy) = (k as i64 / 3 - 1, k as i64 % 3 - 1);
                self.row_from(&mut cursors[k], z + dz, y + dy)
            });
            for span in row {
                let (a, b) = (span.start as i64, span.end as i64);
                let length = (b - a) as u64;
                for (count, &(oz, oy, ox, _)) in intercepts.iter_mut().zip(&CROFTON_DIRECTIONS) {
                    let forward = covered(neighbours[slot(oz, oy)], a + ox, b + ox) as u64;
                    let backward = covered(neighbours[slot(-oz, -oy)], a - ox, b - ox) as u64;
                    *count += 2 * length - forward - backward;
                }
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

/// Voxels of x-range `[a, b)` that a row's sorted, disjoint `spans` hold.
fn covered(spans: &[Span], a: i64, b: i64) -> usize {
    let first = spans.partition_point(|span| (span.end as i64) <= a);
    spans[first..]
        .iter()
        .take_while(|span| (span.start as i64) < b)
        .map(|span| (b.min(span.end as i64) - a.max(span.start as i64)) as usize)
        .sum()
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
