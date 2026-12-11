//! Gaussian pre-smooth + stride-subsample and trilinear displacement upsampling
//! for the multi-resolution Demons pyramid.

/// Gaussian pre-smooth then stride-subsample an image.
///
/// Returns (downsampled_image, coarse_dims) where
/// `coarse_dims[i] = max(1, dims[i] / factor)`.
///
/// # Invariants
/// - Gaussian blur with sigma = 0.5 * factor before subsampling (anti-aliasing).
/// - Coarse voxel (iz, iy, ix) <- fine voxel (iz*factor, iy*factor, ix*factor).
pub(super) fn downsample(image: &[f32], dims: [usize; 3], factor: usize) -> (Vec<f32>, [usize; 3]) {
    let factor = factor.max(1);
    let mut smoothed = image.to_vec();
    let sigma = 0.5 * factor as f64;
    crate::deformable_field_ops::gaussian_smooth_inplace(&mut smoothed, dims.into(), sigma);

    let [nz, ny, nx] = dims;
    let ncz = (nz / factor).max(1);
    let ncy = (ny / factor).max(1);
    let ncx = (nx / factor).max(1);

    let mut out = vec![0.0f32; ncz * ncy * ncx];
    for iz in 0..ncz {
        for iy in 0..ncy {
            for ix in 0..ncx {
                let fz = (iz * factor).min(nz - 1);
                let fy = (iy * factor).min(ny - 1);
                let fx = (ix * factor).min(nx - 1);
                out[iz * ncy * ncx + iy * ncx + ix] = smoothed[fz * ny * nx + fy * nx + fx];
            }
        }
    }
    (out, [ncz, ncy, ncx])
}

/// Trilinear upsample a single displacement field component from a coarser
/// stride level to a finer one.
///
/// `ratio = coarse_factor / fine_factor` (2 between adjacent pyramid levels).
/// Fine voxel `j` is coarse position `j / ratio`, because both levels sample
/// the full image on stride grids (coarse `i` ↔ full `i·coarse_factor`), and
/// each value is multiplied by `ratio` to convert coarse-voxel displacement
/// units into fine-voxel units. Using the array-length ratio instead was wrong
/// whenever a dimension is not divisible by the factor (#1188).
///
/// # Invariants
/// - Boundary conditions: clamp-to-border via trilinear_interpolate.
pub(super) fn upsample_displacement(
    coarse: &[f32],
    coarse_dims: [usize; 3],
    fine_dims: [usize; 3],
    ratio: f32,
) -> Vec<f32> {
    let [nfz, nfy, nfx] = fine_dims;
    let mut out = vec![0.0f32; nfz * nfy * nfx];

    for iz in 0..nfz {
        for iy in 0..nfy {
            for ix in 0..nfx {
                let cz = iz as f32 / ratio;
                let cy = iy as f32 / ratio;
                let cx = ix as f32 / ratio;
                let val = crate::deformable_field_ops::trilinear_interpolate(
                    coarse,
                    coarse_dims.into(),
                    cz,
                    cy,
                    cx,
                );
                out[iz * nfy * nfx + iy * nfx + ix] = ratio * val;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::upsample_displacement;

    /// Regression for #1188: with n = 10 and factors 4 → 2 the coarse/fine
    /// lengths are 2 and 5 (ratio 2.5), but the stride grids are related by
    /// exactly 2. A linear full-resolution field u(x) = 3 + 0.05·x, sampled
    /// exactly at each level, must upsample onto the fine truth.
    #[test]
    fn upsample_uses_level_factor_not_length_ratio() {
        let u = |x: f32| 3.0 + 0.05 * x;
        let (n, coarse_factor, fine_factor) = (10usize, 4usize, 2usize);
        let nc = n / coarse_factor;
        let nf = n / fine_factor;
        // Field varies along x only; z and y are single-voxel axes.
        let coarse: Vec<f32> = (0..nc)
            .map(|i| u((i * coarse_factor) as f32) / coarse_factor as f32)
            .collect();
        let fine = upsample_displacement(
            &coarse,
            [1, 1, nc],
            [1, 1, nf],
            (coarse_factor / fine_factor) as f32,
        );
        // Interior fine voxels whose coarse position lies inside [0, nc - 1].
        for (j, &value) in fine.iter().enumerate().take(2 * (nc - 1) + 1) {
            let truth = u((j * fine_factor) as f32) / fine_factor as f32;
            assert!(
                (value - truth).abs() < 1e-5,
                "fine voxel {j}: {value} vs truth {truth}"
            );
        }
    }
}
