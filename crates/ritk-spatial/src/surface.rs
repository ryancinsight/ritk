//! Deterministic nearest-neighbour queries on oriented 3-D surface samples.
//! Distances are in the caller's physical coordinate system. The caller owns
//! normal direction and sampling density. No points are fabricated at crop planes.

/// A 3-D point with a measured unit normal.
#[derive(Clone, Copy, Debug)]
pub struct SurfacePoint {
    pub xyz: [f64; 3],
    pub normal: [f64; 3],
}

/// Identify distributed landmarks whose pair distances agree under a rigid
/// transform. No assumption about origin, pose, units or anatomical axes.
/// A single bad correspondence cannot drag the others by a least squares fit.
/// Reject malformed, underspecified and collinear point sets.
#[must_use]
pub fn rigid_landmark_inliers(
    pairs: &[([f64; 3], [f64; 3])],
    tolerance: f64,
    min_height: f64,
) -> Vec<usize> {
    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
    }
    if !(3..=1024).contains(&pairs.len())
        || !tolerance.is_finite()
        || tolerance < 0.
        || !min_height.is_finite()
        || min_height <= 0.
        || pairs
            .iter()
            .any(|(a, b)| a.iter().chain(b).any(|x| !x.is_finite()))
    {
        return Vec::new();
    }
    let kept: Vec<_> = pairs
        .iter()
        .enumerate()
        .filter_map(|(i, &(a, b))| {
            let votes = pairs
                .iter()
                .filter(|&&(x, y)| (dist(a, x) - dist(b, y)).abs() <= tolerance)
                .count();
            (votes > pairs.len().div_ceil(2)).then_some(i)
        })
        .collect();
    if kept.len() < 3 {
        return Vec::new();
    }
    for target in [false, true] {
        let point = |i: usize| if target { pairs[i].1 } else { pairs[i].0 };
        let (mut a, mut b, mut longest) = ([0.; 3], [0.; 3], 0.);
        for (k, &i) in kept.iter().enumerate() {
            for &j in &kept[k + 1..] {
                let d = dist(point(i), point(j));
                if d > longest {
                    (a, b, longest) = (point(i), point(j), d);
                }
            }
        }
        if longest < min_height
            || !longest.is_finite()
            || !kept.iter().any(|&i| {
                let c = point(i);
                let t =
                    (0..3).map(|k| (c[k] - a[k]) * (b[k] - a[k])).sum::<f64>() / longest.powi(2);
                dist(c, core::array::from_fn(|k| a[k] + t * (b[k] - a[k]))) >= min_height
            })
        {
            return Vec::new();
        }
    }
    kept
}

#[test]
fn landmark_consensus_rejects_lines_and_a_mislabeled_point() {
    let mut p = [
        [0., 0., 0.],
        [20., 0., 0.],
        [0., 20., 0.],
        [10., 10., 4.],
        [0., 0., 6.],
    ]
    .map(|a| (a, [a[1] + 19., -a[0], a[2]]));
    p[4].1[2] += 100.;
    assert_eq!(rigid_landmark_inliers(&p, 1., 5.), vec![0, 1, 2, 3]);
    assert!(rigid_landmark_inliers(&[p[0], p[0], p[1]], 1., 5.).is_empty());
}

/// Balanced k-d tree over oriented surface samples. The split axis is the
/// widest extent at each level. Subtrees are contiguous in memory.
#[derive(Debug)]
pub struct SurfaceIndex {
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    point: SurfacePoint,
    axis: usize,
}

fn split(nodes: &mut [Node]) {
    if nodes.len() <= 1 {
        return;
    }
    let mut min = nodes[0].point.xyz;
    let mut max = min;
    for n in &*nodes {
        for i in 0..3 {
            min[i] = min[i].min(n.point.xyz[i]);
            max[i] = max[i].max(n.point.xyz[i]);
        }
    }
    let mut axis = 0;
    for i in 1..3 {
        if max[i] - min[i] > max[axis] - min[axis] {
            axis = i;
        }
    }
    let mid = nodes.len() / 2;
    let (left, root, right) =
        nodes.select_nth_unstable_by(mid, |a, b| a.point.xyz[axis].total_cmp(&b.point.xyz[axis]));
    root.axis = axis;
    split(left);
    split(right);
}

fn search(nodes: &[Node], q: [f64; 3], best: &mut f64, hit: &mut Option<SurfacePoint>) {
    if nodes.is_empty() {
        return;
    }
    let mid = nodes.len() / 2;
    let root = nodes[mid];
    let p = root.point.xyz;
    let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
    let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if dist_sq.is_finite() && (dist_sq < *best || (hit.is_none() && dist_sq <= *best)) {
        *best = dist_sq;
        *hit = Some(root.point);
    }
    let offset = d[root.axis];
    let (a, b) = nodes.split_at(mid);
    let (near, far) = if offset < 0. {
        (a, &b[1..])
    } else {
        (&b[1..], a)
    };
    search(near, q, best, hit);
    if offset * offset <= *best {
        search(far, q, best, hit);
    }
}

impl SurfaceIndex {
    /// Validate all points and normalize all normals. Returns `None` for
    /// empty input, nonfinite coordinates, or degenerate normals.
    #[must_use]
    pub fn new(points: &[SurfacePoint]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }
        let mut nodes = Vec::with_capacity(points.len());
        for &point in points {
            let [x, y, z] = point.normal;
            let len = x.hypot(y).hypot(z);
            if !len.is_finite() || len < 1e-12 || !point.xyz.iter().all(|v| v.is_finite()) {
                return None;
            }
            let point = SurfacePoint {
                xyz: point.xyz,
                normal: point.normal.map(|v| v / len),
            };
            nodes.push(Node { point, axis: 0 });
        }
        split(&mut nodes);
        Some(Self { nodes })
    }

    /// Return the nearest sample and its squared Euclidean distance within
    /// the inclusive search radius. Invalid queries return `None`.
    #[must_use]
    pub fn nearest(&self, q: [f64; 3], radius: f64) -> Option<(SurfacePoint, f64)> {
        if radius < 0. || !radius.is_finite() || !q.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut best = radius * radius;
        let mut hit = None;
        search(&self.nodes, q, &mut best, &mut hit);
        hit.map(|p| (p, best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_matches_brute_force_on_uneven_patches() {
        let points: Vec<_> = (0..317)
            .map(|i| SurfacePoint {
                xyz: [
                    f64::from(i % 21),
                    f64::from((i * 5) % 73) - 19.,
                    f64::from(i / 21) * 2.7,
                ],
                normal: [0., 0., 4.],
            })
            .collect();
        let Some(tree) = SurfaceIndex::new(&points) else {
            panic!("valid surface")
        };
        for i in 0..80 {
            let q = [f64::from(i) * 0.43, 3.7, -2.8 + f64::from(i) * 0.83];
            let exact = points
                .iter()
                .map(|p| (0..3).map(|d| (p.xyz[d] - q[d]).powi(2)).sum::<f64>())
                .fold(f64::INFINITY, f64::min);
            for radius in [1., 5., 20., 100.] {
                let result = tree.nearest(q, radius);
                assert_eq!(result.is_some(), exact <= radius * radius);
                if let Some((p, dist)) = result {
                    assert!((p.normal[2] - 1.).abs() < 1e-10 && (dist - exact).abs() < 1e-10);
                }
            }
        }
    }
    #[test]
    fn rejects_invalid_points_and_invalid_queries() {
        let mut p = SurfacePoint {
            xyz: [0.; 3],
            normal: [0.; 3],
        };
        assert!(SurfaceIndex::new(&[p]).is_none());
        p.normal = [1., 0., 0.];
        let Some(tree) = SurfaceIndex::new(&[p]) else {
            panic!("valid point")
        };
        assert!(tree.nearest([1., 0., 0.], 1.).is_some());
        assert!(tree.nearest([f64::NAN; 3], 1.).is_none());
        assert!(tree.nearest([0.; 3], -1.).is_none());
        p.xyz[1] = f64::INFINITY;
        assert!(SurfaceIndex::new(&[p]).is_none());
    }
}
