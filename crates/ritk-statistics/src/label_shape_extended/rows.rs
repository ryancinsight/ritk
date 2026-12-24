//! One label's voxels as sorted runs per row, and the run-length shape
//! kernels on them.
//!
//! Every attribute is computed from the runs alone: moments in closed form
//! per run, and neighbour membership (Crofton intercepts, 6-connected
//! boundary) as interval overlaps with the runs of the neighbouring row, so
//! no dense label grid is read or allocated.

use std::ops::Range;

use super::CROFTON_DIRECTIONS;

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
    pub(super) fn new(runs: impl IntoIterator<Item = Range<usize>>, dims: [usize; 3]) -> Self {
        let width = dims[2].max(1);
        let mut spans = Vec::new();
        for mut run in runs {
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
        Self { dims, spans }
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

    /// Voxels with a 6-connected neighbour outside the label or the grid, as
    /// `[z, y, x]` voxel coordinates. Spans are maximal, so inside a span
    /// only `start + 1 .. end − 1` can be interior, and only where the four
    /// rows `(z ± 1, y)`, `(z, y ± 1)` hold it too.
    pub(super) fn boundary_voxels(&self) -> Vec<[usize; 3]> {
        let mut boundary = Vec::new();
        let (mut interior, mut scratch) = (Vec::new(), Vec::new());
        for span in &self.spans {
            let (z, y) = self.coordinates(span.row);
            interior.clear();
            if span.end - span.start > 2 {
                interior.push((span.start as i64 + 1, span.end as i64 - 1));
            }
            for (dz, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                intersect(&mut interior, self.row(z + dz, y + dy), &mut scratch);
            }
            let mut holes = interior.iter().peekable();
            for x in span.start..span.end {
                let x_signed = x as i64;
                while holes.next_if(|&&(_, end)| end <= x_signed).is_some() {}
                let inside = holes.peek().is_some_and(|&&(start, _)| start <= x_signed);
                if !inside {
                    boundary.push([z as usize, y as usize, x]);
                }
            }
        }
        boundary
    }
}

/// Intersect sorted disjoint ranges `ranges` with the spans of one row.
fn intersect(ranges: &mut Vec<(i64, i64)>, spans: &[Span], scratch: &mut Vec<(i64, i64)>) {
    scratch.clear();
    let (mut i, mut j) = (0, 0);
    while let (Some(&(a, b)), Some(span)) = (ranges.get(i), spans.get(j)) {
        let (c, d) = (span.start as i64, span.end as i64);
        let (start, end) = (a.max(c), b.min(d));
        if start < end {
            scratch.push((start, end));
        }
        if b <= d {
            i += 1;
        } else {
            j += 1;
        }
    }
    std::mem::swap(ranges, scratch);
}
