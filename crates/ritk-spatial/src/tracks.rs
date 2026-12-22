//! Deterministic, dependency-free multiview feature correspondence track graph.
//!
//! Converts pairwise feature matches across camera views into conflict-free
//! correspondence tracks containing at most one keypoint per view, prioritizing
//! reciprocal 3-cycle support and reciprocal best matches before raw descriptor
//! distance.

use std::cmp::Reverse;
use std::collections::BTreeSet;

/// Number of views up to which per-component occupancy fits in an inline 256-bit mask.
const INLINE_VIEW_LIMIT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NodeKey {
    view: usize,
    key: usize,
}

#[derive(Clone, Copy, Debug)]
struct RawEdge {
    u: NodeKey,
    v: NodeKey,
    distance: u32,
    dir_mask: u8,
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    u: usize,
    v: usize,
    distance: u32,
    is_bidirectional: bool,
    is_mutual_best: bool,
    cycle_support: u32,
    mutual_cycle_support: u32,
}

#[derive(Clone, Debug)]
enum ViewSet {
    Inline([u64; 4]),
    Sparse(BTreeSet<usize>),
}

impl ViewSet {
    fn singleton(view: usize, use_inline: bool) -> Self {
        if use_inline {
            let mut bits = [0u64; 4];
            if let Some(word) = bits.get_mut(view / 64) {
                *word |= 1u64 << (view % 64);
            }
            Self::Inline(bits)
        } else {
            let mut set = BTreeSet::new();
            set.insert(view);
            Self::Sparse(set)
        }
    }

    const fn empty(use_inline: bool) -> Self {
        if use_inline {
            Self::Inline([0u64; 4])
        } else {
            Self::Sparse(BTreeSet::new())
        }
    }

    fn conflicts_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => {
                (a[0] & b[0]) != 0 || (a[1] & b[1]) != 0 || (a[2] & b[2]) != 0 || (a[3] & b[3]) != 0
            }
            (Self::Sparse(a), Self::Sparse(b)) => {
                let (Some(&a_min), Some(&a_max), Some(&b_min), Some(&b_max)) =
                    (a.first(), a.last(), b.first(), b.last())
                else {
                    return false;
                };
                if a_max < b_min || b_max < a_min {
                    return false;
                }
                let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
                small.iter().any(|v| large.contains(v))
            }
            (Self::Inline(_), Self::Sparse(_)) | (Self::Sparse(_), Self::Inline(_)) => false,
        }
    }

    fn merge_from(&mut self, mut other: Self) {
        match (self, &mut other) {
            (Self::Inline(a), Self::Inline(b)) => {
                a[0] |= b[0];
                a[1] |= b[1];
                a[2] |= b[2];
                a[3] |= b[3];
            }
            (Self::Sparse(a), Self::Sparse(b)) => {
                if b.len() > a.len() {
                    std::mem::swap(a, b);
                }
                a.extend(b.iter().copied());
            }
            (Self::Inline(_), Self::Sparse(_)) | (Self::Sparse(_), Self::Inline(_)) => {}
        }
    }
}

struct TrackDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
    views: Vec<ViewSet>,
    use_inline: bool,
}

impl TrackDsu {
    fn new(nodes: &[NodeKey], total_views: usize) -> Self {
        let use_inline = total_views <= INLINE_VIEW_LIMIT;
        let n = nodes.len();
        let parent = (0..n).collect();
        let size = vec![1; n];
        let views = nodes
            .iter()
            .map(|node| ViewSet::singleton(node.view, use_inline))
            .collect();
        Self {
            parent,
            size,
            views,
            use_inline,
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    fn try_union(&mut self, a: usize, b: usize) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        if self.views[ra].conflicts_with(&self.views[rb]) {
            return;
        }
        let moved = std::mem::replace(&mut self.views[rb], ViewSet::empty(self.use_inline));
        self.views[ra].merge_from(moved);
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
    }
}

fn canonicalize_and_dedup(
    view_sizes: &[usize],
    matches: &[(usize, usize, usize, usize, u32)],
) -> Vec<RawEdge> {
    let view_count = view_sizes.len();
    let mut raw_edges = Vec::with_capacity(matches.len());
    for &(va, ka, vb, kb, distance) in matches {
        if va >= view_count
            || vb >= view_count
            || va == vb
            || ka >= view_sizes[va]
            || kb >= view_sizes[vb]
        {
            continue;
        }
        let a = NodeKey { view: va, key: ka };
        let b = NodeKey { view: vb, key: kb };
        let edge = if a < b {
            RawEdge {
                u: a,
                v: b,
                distance,
                dir_mask: 1,
            }
        } else {
            RawEdge {
                u: b,
                v: a,
                distance,
                dir_mask: 2,
            }
        };
        raw_edges.push(edge);
    }

    if raw_edges.is_empty() {
        return raw_edges;
    }

    raw_edges.sort_unstable_by_key(|a| (a.u, a.v));
    let mut deduped: Vec<RawEdge> = Vec::with_capacity(raw_edges.len());
    for edge in raw_edges {
        if let Some(last) = deduped.last_mut()
            && last.u == edge.u
            && last.v == edge.v
        {
            last.distance = last.distance.min(edge.distance);
            last.dir_mask |= edge.dir_mask;
        } else {
            deduped.push(edge);
        }
    }
    deduped
}

fn compress_edges(deduped: &[RawEdge]) -> (Vec<NodeKey>, Vec<Edge>) {
    let mut nodes = Vec::with_capacity(deduped.len().saturating_mul(2));
    for edge in deduped {
        nodes.push(edge.u);
        nodes.push(edge.v);
    }
    nodes.sort_unstable();
    nodes.dedup();

    let mut edges = Vec::with_capacity(deduped.len());
    for raw in deduped {
        if let (Ok(u), Ok(v)) = (nodes.binary_search(&raw.u), nodes.binary_search(&raw.v)) {
            edges.push(Edge {
                u,
                v,
                distance: raw.distance,
                is_bidirectional: raw.dir_mask == 3,
                is_mutual_best: false,
                cycle_support: 0,
                mutual_cycle_support: 0,
            });
        }
    }
    (nodes, edges)
}

fn mark_mutual_best(nodes: &[NodeKey], edges: &mut [Edge]) {
    let mut half_edges = Vec::with_capacity(edges.len().saturating_mul(2));
    for (edge_idx, edge) in edges.iter().enumerate() {
        half_edges.push((edge.u, nodes[edge.v].view, edge.distance, edge_idx));
        half_edges.push((edge.v, nodes[edge.u].view, edge.distance, edge_idx));
    }
    half_edges.sort_unstable();

    let mut best_hits = vec![0u8; edges.len()];
    let mut start = 0;
    while start < half_edges.len() {
        let (node, other_view, min_dist, edge_idx) = half_edges[start];
        let mut end = start + 1;
        while end < half_edges.len() && half_edges[end].0 == node && half_edges[end].1 == other_view
        {
            end += 1;
        }
        if end - start == 1 || half_edges[start + 1].2 > min_dist {
            best_hits[edge_idx] += 1;
        }
        start = end;
    }

    for (edge, hits) in edges.iter_mut().zip(best_hits) {
        edge.is_mutual_best = hits == 2;
    }
}

fn count_triangle_support(num_nodes: usize, edges: &mut [Edge]) {
    let mut degree = vec![0usize; num_nodes];
    for edge in edges.iter() {
        degree[edge.u] += 1;
        degree[edge.v] += 1;
    }

    // Orient edges from lower `(degree, id)` to higher `(degree, id)` (Chiba-Nishizeki)
    // so every 3-cycle is enumerated once in `O(E * alpha(G))` without hub blowup.
    let mut out_deg = vec![0usize; num_nodes];
    for edge in edges.iter() {
        let src = if (degree[edge.u], edge.u) < (degree[edge.v], edge.v) {
            edge.u
        } else {
            edge.v
        };
        out_deg[src] += 1;
    }

    let mut offsets = vec![0usize; num_nodes + 1];
    for i in 0..num_nodes {
        offsets[i + 1] = offsets[i] + out_deg[i];
    }
    let mut cursor = offsets[..num_nodes].to_vec();
    let mut adj = vec![(0usize, 0usize); edges.len()];
    for (edge_idx, edge) in edges.iter().enumerate() {
        let (src, dst) = if (degree[edge.u], edge.u) < (degree[edge.v], edge.v) {
            (edge.u, edge.v)
        } else {
            (edge.v, edge.u)
        };
        let slot = cursor[src];
        adj[slot] = (dst, edge_idx);
        cursor[src] += 1;
    }

    let mut mark = vec![usize::MAX; num_nodes];
    let mut cycle_support = vec![0u32; edges.len()];
    let mut mutual_cycle_support = vec![0u32; edges.len()];
    for u in 0..num_nodes {
        let u_neighbors = &adj[offsets[u]..offsets[u + 1]];
        if u_neighbors.is_empty() {
            continue;
        }
        for &(w, e_uw) in u_neighbors {
            mark[w] = e_uw;
        }
        for &(v, e_uv) in u_neighbors {
            for &(w, e_vw) in &adj[offsets[v]..offsets[v + 1]] {
                let e_uw = mark[w];
                if e_uw != usize::MAX {
                    cycle_support[e_uv] = cycle_support[e_uv].saturating_add(1);
                    cycle_support[e_vw] = cycle_support[e_vw].saturating_add(1);
                    cycle_support[e_uw] = cycle_support[e_uw].saturating_add(1);
                    if edges[e_uv].is_mutual_best
                        && edges[e_vw].is_mutual_best
                        && edges[e_uw].is_mutual_best
                    {
                        mutual_cycle_support[e_uv] = mutual_cycle_support[e_uv].saturating_add(1);
                        mutual_cycle_support[e_vw] = mutual_cycle_support[e_vw].saturating_add(1);
                        mutual_cycle_support[e_uw] = mutual_cycle_support[e_uw].saturating_add(1);
                    }
                }
            }
        }
        for &(w, _) in u_neighbors {
            mark[w] = usize::MAX;
        }
    }

    for (i, edge) in edges.iter_mut().enumerate() {
        edge.cycle_support = cycle_support[i];
        edge.mutual_cycle_support = mutual_cycle_support[i];
    }
}

/// Build deterministic, conflict-free multiview feature tracks from pairwise matches.
///
/// Each match tuple is `(view_a, key_a, view_b, key_b, hamming_distance)`.
/// Out-of-bounds indices and same-view self-matches (`view_a == view_b`) are discarded.
/// Duplicate edges between the same pair of keypoints keep the minimum distance and
/// record whether the correspondence appeared in both directions.
///
/// Edges are merged with a conflict-free disjoint-set union ordered by:
/// 1. 3-cycle (triangle) support count (descending),
/// 2. mutually-best 3-cycle support count (descending),
/// 3. reciprocal best-match status within each `(node, other_view)` pair,
/// 4. bidirectional duplicate observation status,
/// 5. Hamming distance (ascending),
/// 6. canonical endpoint IDs (ascending).
///
/// Every returned track contains at most one keypoint per view, is sorted strictly
/// ascending by view index, and has length at least `min_views.max(2)`. The outer
/// track list is sorted deterministically.
#[must_use]
pub fn build_tracks(
    view_sizes: &[usize],
    matches: &[(usize, usize, usize, usize, u32)],
    min_views: usize,
) -> Vec<Vec<(usize, usize)>> {
    let deduped = canonicalize_and_dedup(view_sizes, matches);
    if deduped.is_empty() {
        return Vec::new();
    }

    let (nodes, mut edges) = compress_edges(&deduped);
    if edges.is_empty() {
        return Vec::new();
    }

    mark_mutual_best(&nodes, &mut edges);
    count_triangle_support(nodes.len(), &mut edges);

    edges.sort_unstable_by_key(|edge| {
        (
            Reverse(edge.cycle_support),
            Reverse(edge.mutual_cycle_support),
            Reverse(edge.is_mutual_best),
            Reverse(edge.is_bidirectional),
            edge.distance,
            edge.u,
            edge.v,
        )
    });

    let mut dsu = TrackDsu::new(&nodes, view_sizes.len());
    for edge in &edges {
        dsu.try_union(edge.u, edge.v);
    }

    let required_views = min_views.max(2);
    let mut root_of = vec![0usize; nodes.len()];
    let mut counts = vec![0usize; nodes.len()];
    for (id, root_slot) in root_of.iter_mut().enumerate() {
        let root = dsu.find(id);
        *root_slot = root;
        counts[root] += 1;
    }

    let mut track_slot = vec![usize::MAX; nodes.len()];
    let mut tracks: Vec<Vec<(usize, usize)>> = Vec::new();
    for (root, &count) in counts.iter().enumerate() {
        if count >= required_views {
            track_slot[root] = tracks.len();
            tracks.push(Vec::with_capacity(count));
        }
    }

    for (id, &root) in root_of.iter().enumerate() {
        let slot = track_slot[root];
        if slot != usize::MAX {
            tracks[slot].push((nodes[id].view, nodes[id].key));
        }
    }

    // `nodes` is strictly sorted by `(view, key)` and each component holds at most
    // one keypoint per view, so each track is already strictly ordered by view.
    tracks.sort_unstable();
    tracks
}

#[cfg(test)]
mod tests;
