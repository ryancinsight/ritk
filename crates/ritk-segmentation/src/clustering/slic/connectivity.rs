//! Connectivity enforcement for SLIC superpixels.
//!
//! Merges every face-connected component smaller than `min_component_size`
//! into the adjacent component whose mean intensity is closest, preferring
//! adjacent components of at least `min_component_size` voxels.
//!
//! Each pass labels the components with union-find, gathers each small
//! component's neighbours from one sweep over the voxel faces, and lets every
//! small component pick its target from the sizes and means at the start of
//! the pass, so the result does not depend on merge order. A pass costs
//! O(N · α(N)) plus sorting the face pairs that touch a small component
//! (#1194). Passes repeat until no small component remains, at most
//! [`MAX_PASSES`] times.
//!
//! All neighbor lookups use precomputed C-contiguous strides for pure
//! arithmetic O(1) neighbor-index computation — no per-voxel Vec allocation.

use crate::labeling::union_find::UnionFind;

/// Upper bound on merge passes. One pass merges every small component; more
/// passes are needed only when merged groups are still below the size limit.
pub const MAX_PASSES: usize = 10;

/// Compute C-contiguous (row-major) strides for the given shape.
///
/// `strides[d]` is the number of elements stepped when coordinate `d`
/// increments by 1. For flat index `i`, coordinate in dimension `d` is
/// `(i / strides[d]) % shape[d]`.
fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    // Iterate over `shape` in reverse with `enumerate()`, using the
    // index to write into `strides` and accumulating the stride
    // product. This avoids `clippy::needless_range_loop` (the loop
    // variable would otherwise only index into `strides`/`shape`).
    let mut stride = 1usize;
    for (i, &s) in shape.iter().enumerate().rev() {
        strides[i] = stride;
        stride *= s;
    }
    strides
}

/// Return the flat neighbor index at offset `delta` along dimension `d`.
///
/// Returns `None` when the neighbor is out of the array boundary.
/// No heap allocation; uses the precomputed stride to compute the offset
/// in O(1) with a single bounds check.
#[inline]
fn neighbor_index(
    i: usize,
    d: usize,
    delta: isize,
    shape: &[usize],
    stride: usize,
) -> Option<usize> {
    let coord = (i / stride) % shape[d];
    let nbr_coord = coord as isize + delta;
    if nbr_coord < 0 || nbr_coord >= shape[d] as isize {
        None
    } else {
        Some((i as isize + delta * stride as isize) as usize)
    }
}

/// Merge connected components smaller than `min_size` into the adjacent
/// component with the closest mean intensity, preferring adjacent components
/// of at least `min_size` voxels, then relabel to consecutive integers.
///
/// The merge target is chosen over **all** of a small component's boundary
/// neighbours, as in skimage's `_enforce_label_connectivity_cython`; earlier
/// versions stopped at the first boundary voxel in raster order (#1194).
pub fn enforce_connectivity(
    labels: &mut [u32],
    shape: &[usize],
    _ndim: usize,
    intensities: &[f32],
    min_size: usize,
) {
    let n: usize = shape.iter().product();
    if n == 0 || min_size == 0 {
        return;
    }

    // If all voxels share the same label, skip connectivity enforcement.
    let first = labels[0];
    if labels.iter().all(|&l| l == first) {
        return;
    }

    let strides = compute_strides(shape);
    let mut new_label = labels.to_vec();
    for _ in 0..MAX_PASSES {
        if !merge_small_components(&mut new_label, shape, &strides, intensities, min_size) {
            break;
        }
    }

    // Relabel to consecutive integers 0..actual_k-1.
    let mut label_map = std::collections::HashMap::with_capacity(n);
    let mut next = 0u32;
    for (i, &l) in new_label.iter().enumerate().take(n) {
        let entry = label_map.entry(l).or_insert_with(|| {
            let v = next;
            next += 1;
            v
        });
        labels[i] = *entry;
    }
}

/// Size, intensity sum and label of one connected component.
struct Component {
    size: usize,
    sum: f64,
    label: u32,
}

impl Component {
    fn mean(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "component sizes stay far below 2^53"
        )]
        let size = self.size as f64;
        self.sum / size
    }
}

/// Component-level union-find root, with path halving.
fn root(parent: &mut [usize], mut c: usize) -> usize {
    while parent[c] != c {
        parent[c] = parent[parent[c]];
        c = parent[c];
    }
    c
}

/// Order merge candidates: adjacent components of at least `min_size` first,
/// then by intensity distance, then by component id (raster order).
fn merge_key_cmp(a: (bool, f64, usize), b: (bool, f64, usize)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2))
}

/// One merge pass. Returns `true` when any component was merged.
fn merge_small_components(
    labels: &mut [u32],
    shape: &[usize],
    strides: &[usize],
    intensities: &[f32],
    min_size: usize,
) -> bool {
    let n = labels.len();

    // Face-connected components of equal labels.
    let mut uf = UnionFind::new(n);
    for i in 0..n {
        for (d, &stride) in strides.iter().enumerate() {
            if let Some(nbr) = neighbor_index(i, d, 1, shape, stride)
                && labels[i] == labels[nbr]
            {
                uf.union(i, nbr);
            }
        }
    }

    // Compact component ids in raster order of each component's first voxel.
    let mut comp_of = vec![usize::MAX; n];
    let mut comps: Vec<Component> = Vec::new();
    for i in 0..n {
        let r = uf.find(i);
        if comp_of[r] == usize::MAX {
            comp_of[r] = comps.len();
            comps.push(Component {
                size: 0,
                sum: 0.0,
                label: labels[i],
            });
        }
        let c = comp_of[r];
        comps[c].size += 1;
        comps[c].sum += f64::from(intensities[i]);
        if r != i {
            comp_of[i] = c;
        }
    }
    drop(uf);

    // Boundary pairs (small component, adjacent component), one face sweep.
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        let a = comp_of[i];
        for (d, &stride) in strides.iter().enumerate() {
            if let Some(nbr) = neighbor_index(i, d, 1, shape, stride) {
                let b = comp_of[nbr];
                if a != b {
                    if comps[a].size < min_size {
                        edges.push((a, b));
                    }
                    if comps[b].size < min_size {
                        edges.push((b, a));
                    }
                }
            }
        }
    }
    if edges.is_empty() {
        return false;
    }
    edges.sort_unstable();
    edges.dedup();

    // Each small component picks one target from the pass-start sizes and
    // means, so the choice does not depend on the order of the merges (a
    // running size would let one merged group absorb a whole run of small
    // neighbours). Every small component links once and components of at
    // least `min_size` link nowhere, so each merged set holds at most one of
    // them, and that one keeps its label.
    let mut parent: Vec<usize> = (0..comps.len()).collect();
    let mut changed = false;
    for group in edges.chunk_by(|x, y| x.0 == y.0) {
        let a = group[0].0;
        let mean_a = comps[a].mean();
        let best = group
            .iter()
            .map(|&(_, b)| {
                (
                    comps[b].size < min_size,
                    (mean_a - comps[b].mean()).abs(),
                    b,
                )
            })
            .min_by(|x, y| merge_key_cmp(*x, *y));
        if let Some((_, _, b)) = best {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
                changed = true;
            }
        }
    }
    if !changed {
        return false;
    }

    // Label each merged set with its keeper: the component of at least
    // `min_size`, else the largest small one, else the first in raster order.
    let mut keeper: Vec<usize> = (0..comps.len()).collect();
    for c in 0..comps.len() {
        let r = root(&mut parent, c);
        let k = keeper[r];
        if (comps[c].size, std::cmp::Reverse(c)) > (comps[k].size, std::cmp::Reverse(k)) {
            keeper[r] = c;
        }
    }
    for (i, label) in labels.iter_mut().enumerate() {
        let r = root(&mut parent, comp_of[i]);
        *label = comps[keeper[r]].label;
    }
    changed
}

#[cfg(test)]
#[path = "tests_connectivity.rs"]
mod tests;
