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

    /// Voxel-coordinate centroid `[cz, cy, cx]` from exact integer sums.
    pub(super) fn centroid(&self) -> [f64; 3] {
        let (mut sum_z, mut sum_y, mut sum_x) = (0_u128, 0_u128, 0_u128);
        for span in &self.spans {
            let (z, y) = self.coordinates(span.row);
            let length = (span.end - span.start) as u128;
            sum_z += z as u128 * length;
            sum_y += y as u128 * length;
            // Σ_{x=start}^{end-1} x = (start + end − 1)·length / 2.
            sum_x += (span.start + span.end - 1) as u128 * length / 2;
        }
        let n = self.count() as f64;
        [sum_z as f64 / n, sum_y as f64 / n, sum_x as f64 / n]
    }

    /// Second central moments in physical coordinates, per voxel:
    /// `[zz, yy, xx, zy, zx, yx]`. Along a span z and y are constant and
    /// `Σ (u+i)`, `Σ (u+i)²` over `i < L` have closed forms with
    /// `u = start − cx`.
    pub(super) fn central_moments(&self, centroid: [f64; 3], spacing: [f64; 3]) -> [f64; 6] {
        let [cz, cy, cx] = centroid;
        let [sz, sy, sx] = spacing;
        let mut m = [0.0_f64; 6];
        for span in &self.spans {
            let (z, y) = self.coordinates(span.row);
            let length = (span.end - span.start) as f64;
            let u = span.start as f64 - cx;
            let s1 = length * (length - 1.0) / 2.0;
            let s2 = (length - 1.0) * length * (2.0 * length - 1.0) / 6.0;
            let pz = (z as f64 - cz) * sz;
            let py = (y as f64 - cy) * sy;
            let sum_px = sx * (length * u + s1);
            let sum_px2 = sx * sx * (length * u * u + 2.0 * u * s1 + s2);
            m[0] += length * pz * pz;
            m[1] += length * py * py;
            m[2] += sum_px2;
            m[3] += length * pz * py;
            m[4] += pz * sum_px;
            m[5] += py * sum_px;
        }
        let n = self.count() as f64;
        m.map(|value| value / n)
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
