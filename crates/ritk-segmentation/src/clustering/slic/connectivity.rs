//! SLIC connectivity enforcement (#1194).
//!
//! One sweep over voxel faces selects targets from pass-start sizes and
//! means, independently of merge order. Each pass costs O(D · N · α(N))
//! for N voxels in D dimensions and uses O(N) memory.

use crate::labeling::union_find::UnionFind;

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
/// A rectangular grid is face-connected. Unless only one component remains,
/// each small component has a neighbour and joins one in every pass. A merged
/// group still below the target therefore contains at least two previously
/// small components. Relabelling can only coalesce groups. By induction the
/// smallest unresolved component after k passes has at least 2^k voxels.
/// Thus ceil(log₂(min(N, min_size))) passes suffice, even if min_size > N.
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
        labels.fill(0);
        return;
    }

    let strides = compute_strides(shape);
    let mut new_label = labels.to_vec();
    // For m > 0, ceil(log₂(m)) is the bit length of m − 1.
    let passes = usize::BITS - (n.min(min_size) - 1).leading_zeros();
    for _ in 0..passes {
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
    // Two maximal pixels already overflow f32. Even 2^64 finite pixels sum below 2^192.
    sum: f64,
    label: u32,
}

impl Component {
    fn mean(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "size is exact through 2^53, then rounds to nearest in the mean"
        )]
        let size = self.size as f64;
        self.sum / size
    }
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
        comp_of[i] = c;
    }
    drop(uf);

    if comps.len() == 1 || comps.iter().all(|c| c.size >= min_size) {
        return false;
    }

    // Each face contributes two directed candidates. Minimum in a total
    // order is idempotent, so repeated faces have no effect and we need
    // only one entry per component. All keys use pass-start sizes and means.
    let mut targets = vec![None; comps.len()];
    let mut consider = |a: usize, b: usize| {
        if comps[a].size < min_size {
            let distance = (comps[a].mean() - comps[b].mean()).abs();
            // Absolute values have a clear sign bit. Unsigned bit order
            // equals total_cmp here. Raster id breaks equal-distance ties.
            let key = (comps[b].size < min_size, distance.to_bits(), b);
            if targets[a].is_none_or(|best| key < best) {
                targets[a] = Some(key);
            }
        }
    };
    for i in 0..n {
        for (d, &stride) in strides.iter().enumerate() {
            if let Some(nbr) = neighbor_index(i, d, 1, shape, stride)
                && comp_of[i] != comp_of[nbr]
            {
                consider(comp_of[i], comp_of[nbr]);
                consider(comp_of[nbr], comp_of[i]);
            }
        }
    }

    // Each small component selects one edge. Components at or above the
    // target select none, so each merged group has at most one such sink.
    let mut groups = UnionFind::new(comps.len());
    for (a, target) in targets.into_iter().enumerate() {
        if let Some((_, _, b)) = target {
            groups.union(a, b);
        }
    }

    // Label each merged set with its keeper: the component of at least
    // `min_size`, else the largest small one, else the first in raster order.
    let mut keeper: Vec<usize> = (0..comps.len()).collect();
    for c in 0..comps.len() {
        let r = groups.find(c);
        let k = keeper[r];
        if (comps[c].size, std::cmp::Reverse(c)) > (comps[k].size, std::cmp::Reverse(k)) {
            keeper[r] = c;
        }
    }
    for (i, label) in labels.iter_mut().enumerate() {
        let r = groups.find(comp_of[i]);
        *label = comps[keeper[r]].label;
    }
    true
}
