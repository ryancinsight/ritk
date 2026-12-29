//! Patch-wide weighted voting over the atlas labels.

/// Shares of the vote closer than this are a tie. Weights that are equal on
/// paper come out of the linear solve with different last digits, and those must
/// not decide a label.
const TIE: f64 = 1e-6;

/// Weights of consecutive axial slices, each `atlases` planes of `rows × columns`.
#[derive(Clone, Copy)]
pub(super) struct WeightWindow<'a> {
    pub(super) weights: &'a [f32],
    /// Volume slice that the window begins at.
    pub(super) first: usize,
    pub(super) atlases: usize,
    /// Extent of the whole volume.
    pub(super) dims: [usize; 3],
    /// Patch radius, at most the longest side of the volume.
    pub(super) reach: usize,
}

impl WeightWindow<'_> {
    /// Slices whose patches contain slice `iz`.
    pub(super) fn neighbours(reach: usize, len: usize, at: usize) -> std::ops::Range<usize> {
        at.saturating_sub(reach)..(at + reach + 1).min(len)
    }

    /// Fuse slice `iz`: every voxel gives its weights to its whole patch, so an
    /// atlas's vote at a voxel is the sum of its weights over the patch there.
    pub(super) fn fuse_slice(
        &self,
        iz: usize,
        atlas_labels: &[&[u32]],
        labels: &mut [u32],
        confidence: &mut [f32],
    ) {
        let [nz, ny, nx] = self.dims;
        let slice = ny * nx;
        let planes = self.atlases * slice;
        let mut summed = vec![0.0f64; planes];
        let depth = Self::neighbours(self.reach, nz, iz);
        for z in depth.clone() {
            let begin = (z - self.first) * planes;
            for (sum, &weight) in summed.iter_mut().zip(&self.weights[begin..begin + planes]) {
                *sum += f64::from(weight);
            }
        }
        let mut along_y = vec![0.0f64; planes];
        sum_neighbours(&summed, &mut along_y, ny, nx, self.reach);
        sum_neighbours(&along_y, &mut summed, nx, 1, self.reach);

        let mut votes: Vec<(u32, f64)> = Vec::with_capacity(self.atlases);
        for iy in 0..ny {
            let height = Self::neighbours(self.reach, ny, iy).len();
            for ix in 0..nx {
                let in_slice = iy * nx + ix;
                votes.clear();
                for (atlas, map) in atlas_labels.iter().enumerate() {
                    let label = map[iz * slice + in_slice];
                    let weight = summed[atlas * slice + in_slice];
                    // There are at most as many labels as atlases, so a scan
                    // beats a map.
                    match votes.iter_mut().find(|(seen, _)| *seen == label) {
                        Some((_, total)) => *total += weight,
                        None => votes.push((label, weight)),
                    }
                }
                // Each voxel's weights add up to one.
                let voters = depth.len() * height * Self::neighbours(self.reach, nx, ix).len();
                let (label, share) = winner(&votes, voters as f64);
                labels[in_slice] = label;
                confidence[in_slice] = share as f32;
            }
        }
    }
}

/// The label with the largest share of `voters`, the smallest one on a tie.
fn winner(votes: &[(u32, f64)], voters: f64) -> (u32, f64) {
    let most = votes
        .iter()
        .fold(0.0f64, |most, (_, weight)| most.max(*weight));
    let (label, weight) = votes
        .iter()
        .filter(|(_, weight)| most - weight <= TIE * voters)
        .min_by_key(|(label, _)| *label)
        .copied()
        .unwrap_or_default();
    (label, weight / voters)
}

/// Sum each element with its neighbours up to `reach` away along an axis of
/// `len` elements `stride` apart.
fn sum_neighbours(from: &[f64], to: &mut [f64], len: usize, stride: usize, reach: usize) {
    for (from, to) in from
        .chunks_exact(len * stride)
        .zip(to.chunks_exact_mut(len * stride))
    {
        for (at, sums) in to.chunks_exact_mut(stride).enumerate() {
            sums.fill(0.0);
            for near in WeightWindow::neighbours(reach, len, at) {
                for (sum, value) in sums.iter_mut().zip(&from[near * stride..]) {
                    *sum += value;
                }
            }
        }
    }
}
