//! Compressed slice offsets into shared point pairs. No per-redraw allocation.
use super::{Point, TractOverlay};
use anyhow::{ensure, Result};

#[derive(Debug, Default)]
pub(super) struct Index {
    offsets: Vec<u32>,
    edges: Vec<u32>,
}

pub(super) fn build(points: &[Point], edges: &[u32], shape: [usize; 3]) -> Result<[Index; 3]> {
    let mut indices = [Index::default(), Index::default(), Index::default()];
    // Cap the expansion of long, densely crossing segments across all axes.
    let mut remaining = 64 * 1024 * 1024;
    for (axis, index) in indices.iter_mut().enumerate() {
        let n = shape[axis];
        let span = |edge: u32| {
            let i = edge as usize;
            let (a, b) = (points[i][axis], points[i + 1][axis]);
            let first = ((a.min(b) + 0.5) as usize).min(n - 1);
            let end = ((a.max(b) + 0.5).ceil() as usize).clamp(first + 1, n);
            first..end
        };
        index.offsets.resize(n + 1, 0);
        let mut total = 0;
        for &edge in edges {
            let range = span(edge);
            ensure!(
                range.len() <= remaining,
                "Tract slice index exceeds 256 MiB"
            );
            remaining -= range.len();
            total += range.len();
            for slot in &mut index.offsets[range] {
                *slot += 1;
            }
        }
        // Exclusive prefix sums, then fill backwards so each cursor
        // becomes the permanent start offset of its slice.
        let mut sum = 0;
        for value in &mut index.offsets {
            sum += *value;
            *value = sum;
        }
        index.edges.try_reserve_exact(total)?;
        index.edges.resize(total, 0);
        for &edge in edges.iter().rev() {
            for cursor in &mut index.offsets[span(edge)] {
                *cursor -= 1;
                index.edges[*cursor as usize] = edge;
            }
        }
    }
    Ok(indices)
}

impl TractOverlay {
    pub(crate) fn segments(
        &self,
        axis: usize,
        slice: usize,
    ) -> impl Iterator<Item = (Point, Point)> + '_ {
        let edges = self
            .slices
            .get(axis)
            .and_then(|index| {
                let start = *index.offsets.get(slice)? as usize;
                let end = *index.offsets.get(slice + 1)? as usize;
                Some(&index.edges[start..end])
            })
            .unwrap_or_default();
        edges.iter().map(move |&edge| {
            let i = edge as usize;
            let (a, b) = (self.points[i], self.points[i + 1]);
            let delta = b[axis] - a[axis];
            if delta == 0. {
                return (a, b);
            }
            let at = |x: f32| lerp(a, b, ((x - a[axis]) / delta).clamp(0., 1.));
            let half = 0.5 * delta.signum();
            (at(slice as f32 - half), at(slice as f32 + half))
        })
    }
}

fn lerp(a: Point, b: Point, t: f32) -> Point {
    if t == 0. {
        return a;
    }
    if t == 1. {
        return b;
    }
    std::array::from_fn(|i| (b[i] - a[i]).mul_add(t, a[i]))
}

/// Parametric slab intersection, including segments whose endpoints are both outside.
pub(super) fn clip(a: Point, b: Point, min: Point, max: Point) -> Option<(Point, Point)> {
    let (mut start, mut end) = (0.0f32, 1.0f32);
    for i in 0..3 {
        let d = b[i] - a[i];
        if d == 0. {
            if a[i] < min[i] || a[i] > max[i] {
                return None;
            }
        } else {
            let lo = (min[i] - a[i]) / d;
            let hi = (max[i] - a[i]) / d;
            start = start.max(lo.min(hi));
            end = end.min(lo.max(hi));
        }
    }
    (start < end && a != b).then(|| (lerp(a, b, start), lerp(a, b, end)))
}
