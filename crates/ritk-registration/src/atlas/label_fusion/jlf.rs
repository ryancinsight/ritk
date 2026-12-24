//! Joint Label Fusion (Wang et al. 2013).

use crate::error::RegistrationError;

use super::solver::solve_in_place;
use super::{validate_atlas_labels, LabelFusionConfig, LabelFusionResult, PatchNormalization};

/// Joint Label Fusion (Wang et al. 2013).
///
/// Computes per-voxel atlas weights from the joint errors of the warped atlas
/// intensity patches against the target, then performs weighted voting over the
/// atlas label maps. See the [module-level documentation](super) for the full
/// mathematical specification. Axial slices run in parallel.
///
/// # Errors
///
/// - [`RegistrationError::InvalidConfiguration`] if `atlas_images` is empty, or
///   if `config.alpha` or `config.error_exponent` is not positive and finite.
/// - [`RegistrationError::DimensionMismatch`] if `atlas_images` and
///   `atlas_labels` have different lengths, or if any buffer length differs
///   from the product of `dims`.
pub fn joint_label_fusion(
    target: &[f32],
    atlas_images: &[&[f32]],
    atlas_labels: &[&[u32]],
    dims: [usize; 3],
    config: &LabelFusionConfig,
) -> Result<LabelFusionResult, RegistrationError> {
    config.validate()?;
    validate_volumes(target, atlas_images, atlas_labels, dims)?;

    let [nz, ny, nx] = dims;
    let n_voxels = nz * ny * nx;
    let mut labels = vec![0u32; n_voxels];
    let mut confidence = vec![0.0f32; n_voxels];
    if n_voxels == 0 {
        return Ok(LabelFusionResult { labels, confidence });
    }

    moirai::for_each_chunk_pair_mut_enumerated_with::<moirai::Adaptive, _, _, _>(
        &mut labels,
        &mut confidence,
        ny * nx,
        |iz, slice_labels, slice_confidence| {
            let mut workspace = Workspace::new(atlas_images.len(), config.patch_radius);
            for iy in 0..ny {
                for ix in 0..nx {
                    let patch = Patch::around([iz, iy, ix], dims, config.patch_radius);
                    workspace.read_errors(target, atlas_images, &patch, config.normalization);
                    workspace.weigh_atlases(config);
                    let in_slice = iy * nx + ix;
                    let voxel = iz * ny * nx + in_slice;
                    let (label, weight) = workspace.vote(atlas_labels.iter().map(|l| l[voxel]));
                    slice_labels[in_slice] = label;
                    slice_confidence[in_slice] = weight as f32;
                }
            }
        },
    );

    Ok(LabelFusionResult { labels, confidence })
}

fn validate_volumes(
    target: &[f32],
    atlas_images: &[&[f32]],
    atlas_labels: &[&[u32]],
    [nz, ny, nx]: [usize; 3],
) -> Result<(), RegistrationError> {
    if atlas_images.is_empty() {
        return Err(RegistrationError::InvalidConfiguration(
            "atlas_images is empty; at least one atlas is required".into(),
        ));
    }
    if atlas_labels.len() != atlas_images.len() {
        return Err(RegistrationError::DimensionMismatch(format!(
            "atlas_images count {} != atlas_labels count {}",
            atlas_images.len(),
            atlas_labels.len()
        )));
    }
    let n_voxels = nz * ny * nx;
    if target.len() != n_voxels {
        return Err(RegistrationError::DimensionMismatch(format!(
            "target length {} != dims product {n_voxels}",
            target.len()
        )));
    }
    for (i, image) in atlas_images.iter().enumerate() {
        if image.len() != n_voxels {
            return Err(RegistrationError::DimensionMismatch(format!(
                "atlas_images[{i}] length {} != dims product {n_voxels}",
                image.len()
            )));
        }
    }
    validate_atlas_labels(atlas_labels, n_voxels)
}

/// A cubic patch clipped to the volume, as runs of voxels along x.
struct Patch {
    /// Flat index of the first voxel of the first run.
    start: usize,
    /// Extent along z, y and x.
    extent: [usize; 3],
    /// Flat distance between neighbours along z and y.
    stride: [usize; 2],
}

impl Patch {
    fn around(center: [usize; 3], dims: [usize; 3], radius: usize) -> Self {
        let low = center.map(|c| c.saturating_sub(radius));
        let mut extent = [0; 3];
        for axis in 0..3 {
            let high = center[axis].saturating_add(radius).min(dims[axis] - 1);
            extent[axis] = high - low[axis] + 1;
        }
        let stride = [dims[1] * dims[2], dims[2]];
        Self {
            start: low[0] * stride[0] + low[1] * stride[1] + low[2],
            extent,
            stride,
        }
    }

    fn len(&self) -> usize {
        self.extent.iter().product()
    }

    /// Append this patch of `image` to `out`.
    fn read_into(&self, image: &[f32], out: &mut Vec<f64>) {
        for z in 0..self.extent[0] {
            for y in 0..self.extent[1] {
                let row = self.start + z * self.stride[0] + y * self.stride[1];
                out.extend(
                    image[row..row + self.extent[2]]
                        .iter()
                        .map(|&v| f64::from(v)),
                );
            }
        }
    }
}

/// Shift and scale that prepare `patch` for comparison, as `(v - shift) * scale`.
///
/// Normalized, that is zero mean and unit sample variance. A constant patch has
/// no variance to scale by, and its shift alone turns it into zeros.
fn preparation(patch: &[f64], normalization: PatchNormalization) -> (f64, f64) {
    match normalization {
        PatchNormalization::None => (0.0, 1.0),
        PatchNormalization::ZeroMeanUnitVariance => {
            let mean = sum_pairs(patch, patch, |v, _| v) / patch.len() as f64;
            let squares = sum_pairs(patch, patch, |v, _| (v - mean) * (v - mean));
            let variance = squares / degrees_of_freedom(patch.len());
            if variance > 0.0 {
                (mean, variance.sqrt().recip())
            } else {
                (mean, 1.0)
            }
        }
    }
}

/// Divisor of a sample variance or covariance over `len` voxels; a one-voxel
/// patch keeps its product as it is.
fn degrees_of_freedom(len: usize) -> f64 {
    len.saturating_sub(1).max(1) as f64
}

/// Sum of `term` over the paired elements in four independent lanes, which the
/// compiler can vectorize where a single running sum has to stay in order.
fn sum_pairs(a: &[f64], b: &[f64], term: impl Fn(f64, f64) -> f64) -> f64 {
    let (a_lanes, a_rest) = a.as_chunks::<4>();
    let (b_lanes, b_rest) = b.as_chunks::<4>();
    let mut sums = [0.0f64; 4];
    for (x, y) in a_lanes.iter().zip(b_lanes) {
        for lane in 0..4 {
            sums[lane] += term(x[lane], y[lane]);
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(&x, &y)| term(x, y)).sum();
    sums.iter().sum::<f64>() + rest
}

/// Per-slice buffers, so that no voxel allocates.
pub(super) struct Workspace {
    atlases: usize,
    target: Vec<f64>,
    /// `|A_i(q) − T(q)|`, one patch after the other in atlas order.
    pub(super) errors: Vec<f64>,
    matrix: Vec<f64>,
    pub(super) weights: Vec<f64>,
    votes: Vec<(u32, f64)>,
}

impl Workspace {
    pub(super) fn new(atlases: usize, patch_radius: usize) -> Self {
        // An estimate only: the patch is clipped to the volume, and a radius
        // past it must not ask for memory it never uses.
        let patch = patch_radius.min(8) * 2 + 1;
        let patch = patch * patch * patch;
        Self {
            atlases,
            target: Vec::with_capacity(patch),
            errors: Vec::with_capacity(atlases * patch),
            matrix: vec![0.0; atlases * atlases],
            weights: vec![0.0; atlases],
            votes: Vec::with_capacity(atlases),
        }
    }

    fn read_errors(
        &mut self,
        target: &[f32],
        atlas_images: &[&[f32]],
        patch: &Patch,
        normalization: PatchNormalization,
    ) {
        self.target.clear();
        patch.read_into(target, &mut self.target);
        let (shift, scale) = preparation(&self.target, normalization);
        for value in &mut self.target {
            *value = (*value - shift) * scale;
        }
        self.errors.clear();
        for image in atlas_images {
            let begin = self.errors.len();
            patch.read_into(image, &mut self.errors);
            let values = &mut self.errors[begin..];
            let (shift, scale) = preparation(values, normalization);
            for (value, reference) in values.iter_mut().zip(&self.target) {
                *value = ((*value - shift) * scale - reference).abs();
            }
        }
        debug_assert_eq!(self.errors.len(), self.atlases * patch.len());
    }

    /// Turn `errors` into weights: build `M`, solve `M w = 1`, clamp and
    /// normalize.
    pub(super) fn weigh_atlases(&mut self, config: &LabelFusionConfig) {
        let n = self.atlases;
        let patch = self.errors.len() / n;
        let scale = degrees_of_freedom(patch).recip();
        for (i, a) in self.errors.chunks_exact(patch).enumerate() {
            for (j, b) in self.errors.chunks_exact(patch).take(i + 1).enumerate() {
                let joint_error = sum_pairs(a, b, |x, y| x * y) * scale;
                let entry = if config.error_exponent == 2.0 {
                    joint_error * joint_error
                } else {
                    joint_error.powf(config.error_exponent)
                };
                self.matrix[i * n + j] = entry;
                self.matrix[j * n + i] = entry;
            }
            self.matrix[i * n + i] += config.alpha;
        }

        self.weights.fill(1.0);
        let solved = solve_in_place(&mut self.matrix, &mut self.weights);
        let mut sum = 0.0;
        if solved {
            for weight in &mut self.weights {
                *weight = weight.max(0.0);
                sum += *weight;
            }
        }
        if sum > 0.0 && sum.is_finite() {
            for weight in &mut self.weights {
                *weight /= sum;
            }
        } else {
            self.weights.fill(1.0 / n as f64);
        }
    }

    /// Label with the most weight behind it, the smallest one on a tie.
    fn vote(&mut self, labels: impl Iterator<Item = u32>) -> (u32, f64) {
        self.votes.clear();
        for (label, &weight) in labels.zip(&self.weights) {
            // There are at most as many labels as atlases, so a scan beats a map.
            match self.votes.iter_mut().find(|(seen, _)| *seen == label) {
                Some((_, total)) => *total += weight,
                None => self.votes.push((label, weight)),
            }
        }
        let mut best = (0, -1.0);
        for &(label, weight) in &self.votes {
            if weight > best.1 || (weight == best.1 && label < best.0) {
                best = (label, weight);
            }
        }
        best
    }
}
