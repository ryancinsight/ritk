//! 3-D thinning tests and internal predicate / trait tests.

use super::*;
use ritk_core::image::Image;
use ritk_core::spatial::{Direction, Point, Spacing};
use ritk_image::tensor::Tensor;

// ── D = 3 tests ──────────────────────────────────────────────────────

#[test]
fn test_3d_empty_stays_empty() {
    let image = make_mask_3d(vec![0.0; 27], [3, 3, 3]);
    let result = Skeletonization::new().apply(&image);
    assert_eq!(count_fg_3d(&result), 0);
}

#[test]
fn test_3d_single_voxel_preserved() {
    let mut vals = vec![0.0_f32; 27];
    vals[13] = 1.0; // center of 3×3×3
    let image = make_mask_3d(vals, [3, 3, 3]);
    let result = Skeletonization::new().apply(&image);
    let v = values_3d(&result);
    assert_eq!(v[13], 1.0);
    assert_eq!(count_fg_3d(&result), 1);
}

#[test]
fn test_3d_straight_line_preserved() {
    // 1×1×7 line (all foreground): already 1-voxel wide.
    // Endpoints have 1 neighbor each; interior voxels have 2 neighbors
    // and are NOT simple (T₂₆ = 2 when neighbors are disconnected).
    // The line is preserved.
    let image = make_mask_3d(vec![1.0_f32; 7], [1, 1, 7]);
    let result = Skeletonization::new().apply(&image);
    assert_eq!(
        count_fg_3d(&result),
        7,
        "1-voxel-wide line must be fully preserved"
    );
}

#[test]
fn test_3d_cube_thins_to_smaller() {
    // 5×5×5 filled cube → skeleton is strictly smaller.
    let n = 5 * 5 * 5;
    let image = make_mask_3d(vec![1.0_f32; n], [5, 5, 5]);
    let result = Skeletonization::new().apply(&image);
    let skel_count = count_fg_3d(&result);
    assert!(skel_count > 0, "skeleton must be non-empty");
    assert!(
        skel_count < n,
        "skeleton ({skel_count}) must be strictly smaller than cube ({n})"
    );
}

#[test]
fn test_3d_skeleton_is_subset() {
    let orig = vec![1.0_f32; 125]; // 5×5×5
    let image = make_mask_3d(orig.clone(), [5, 5, 5]);
    let result = Skeletonization::new().apply(&image);
    let skel = values_3d(&result);
    for (i, (&s, &o)) in skel.iter().zip(orig.iter()).enumerate() {
        if s > 0.5 {
            assert!(o > 0.5, "skeleton voxel {i} must be within original mask");
        }
    }
}

#[test]
fn test_3d_binary_output() {
    let image = make_mask_3d(vec![1.0_f32; 27], [3, 3, 3]);
    let result = Skeletonization::new().apply(&image);
    for &v in values_3d(&result).iter() {
        assert!(v == 0.0 || v == 1.0, "output must be binary, got {v}");
    }
}

#[test]
fn test_3d_topology_preserved() {
    // Two separate 3×3×3 cubes in a 3×3×9 image.
    let (nz, ny, nx) = (3, 3, 9);
    let mut vals = vec![0.0_f32; nz * ny * nx];
    // Cube 1: z=0..3, y=0..3, x=0..3
    for iz in 0..3 {
        for iy in 0..3 {
            for ix in 0..3 {
                vals[iz * ny * nx + iy * nx + ix] = 1.0;
            }
        }
    }
    // Cube 2: z=0..3, y=0..3, x=6..9
    for iz in 0..3 {
        for iy in 0..3 {
            for ix in 6..9 {
                vals[iz * ny * nx + iy * nx + ix] = 1.0;
            }
        }
    }
    let cc_before = count_components_3d(&vals, nz, ny, nx);
    assert_eq!(cc_before, 2);
    let image = make_mask_3d(vals, [nz, ny, nx]);
    let result = Skeletonization::new().apply(&image);
    let skel = values_3d(&result);
    let cc_after = count_components_3d(&skel, nz, ny, nx);
    assert_eq!(
        cc_after, cc_before,
        "3-D connected component count must be preserved"
    );
}

#[test]
fn test_3d_spatial_metadata_preserved() {
    let tensor = Tensor::<f32, TestBackend>::from_slice([3, 3, 3], &[1.0_f32; 27])
        .expect("test tensor is valid");
    let origin = Point::new([1.0, 2.0, 3.0]);
    let spacing = Spacing::new([0.5, 1.0, 2.0]);
    let direction = Direction::identity();
    let image = Image::new(tensor, origin, spacing, direction)
        .expect("invariant: fixture tensor has the declared rank");
    let result = Skeletonization::new().apply(&image);
    assert_eq!(result.origin(), &origin);
    assert_eq!(result.spacing(), &spacing);
    assert_eq!(result.direction(), &direction);
}

// ── Internal predicate tests ─────────────────────────────────────────

#[test]
fn test_fg_components_26_single_component() {
    // All 26 neighbors are foreground → 1 component.
    let mut local = [true; 27];
    local[13] = false; // center excluded by convention in the function
    assert_eq!(fg_components_26(&local), 1);
}

#[test]
fn test_fg_components_26_two_components() {
    // Only two opposite corners: (0,0,0)=idx 0 and (2,2,2)=idx 26.
    // Chebyshev distance = 2 → not 26-adjacent → 2 components.
    let mut local = [false; 27];
    local[0] = true; // (0,0,0)
    local[26] = true; // (2,2,2)
    assert_eq!(fg_components_26(&local), 2);
}

#[test]
fn test_fg_components_26_empty() {
    let local = [false; 27];
    assert_eq!(fg_components_26(&local), 0);
}

#[test]
fn test_fg_components_26_adjacent_corners() {
    // (0,0,0) and (1,1,1)=center is excluded, (0,0,1) and (0,1,0).
    // (0,0,0)=0, (0,0,1)=1, (0,1,0)=3.
    // (0,0,0) is 26-adjacent to (0,0,1) (differ by 1 in x) → connected.
    // (0,0,0) is 26-adjacent to (0,1,0) (differ by 1 in y) → connected.
    // All form 1 component.
    let mut local = [false; 27];
    local[0] = true; // (0,0,0)
    local[1] = true; // (0,0,1)
    local[3] = true; // (0,1,0)
    assert_eq!(fg_components_26(&local), 1);
}

// ── Trait / API parity test ──────────────────────────────────────────

#[test]
fn test_morphological_operation_trait() {
    use crate::morphology::MorphologicalOperation;
    let image = make_mask_3d(vec![1.0_f32; 27], [3, 3, 3]);
    let via_method = Skeletonization::new().apply(&image);
    let via_trait: Image<f32, TestBackend, 3> = <Skeletonization as MorphologicalOperation<
        TestBackend,
        3,
    >>::apply(&Skeletonization::new(), &image);
    assert_eq!(values_3d(&via_method), values_3d(&via_trait));
}

#[test]
fn test_default_impl() {
    let s = Skeletonization;
    let image = make_mask_2d(vec![1.0_f32; 9], [3, 3]);
    let result = s.apply(&image);
    assert_eq!(count_fg_2d(&result), 1);
}

/// Count 6-connected background components of the volume padded by one
/// background voxel; every component except the outside one is a cavity.
fn count_cavities_3d(flat: &[f32], nz: usize, ny: usize, nx: usize) -> usize {
    let (pz, py, px) = (nz + 2, ny + 2, nx + 2);
    let mut background = vec![true; pz * py * px];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if flat[z * ny * nx + y * nx + x] > 0.5 {
                    background[(z + 1) * py * px + (y + 1) * px + (x + 1)] = false;
                }
            }
        }
    }
    let mut visited = vec![false; background.len()];
    let mut components = 0usize;
    for start in 0..background.len() {
        if !background[start] || visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        let mut stack = vec![start];
        while let Some(curr) = stack.pop() {
            let (z, y, x) = (curr / (py * px), (curr / px) % py, curr % px);
            let mut push = |nzi: usize, nyi: usize, nxi: usize| {
                let ni = nzi * py * px + nyi * px + nxi;
                if background[ni] && !visited[ni] {
                    visited[ni] = true;
                    stack.push(ni);
                }
            };
            if z > 0 {
                push(z - 1, y, x);
            }
            if z + 1 < pz {
                push(z + 1, y, x);
            }
            if y > 0 {
                push(z, y - 1, x);
            }
            if y + 1 < py {
                push(z, y + 1, x);
            }
            if x > 0 {
                push(z, y, x - 1);
            }
            if x + 1 < px {
                push(z, y, x + 1);
            }
        }
    }
    components - 1
}

/// Regression for #1203: a hollow cube (one component enclosing one cavity)
/// must keep its cavity; the T₂₆-only test punctured the shell.
#[test]
fn test_3d_hollow_cube_keeps_its_cavity() {
    let (nz, ny, nx) = (11, 11, 11);
    let mut vals = vec![0.0_f32; nz * ny * nx];
    for z in 1..10 {
        for y in 1..10 {
            for x in 1..10 {
                let interior = (3..8).contains(&z) && (3..8).contains(&y) && (3..8).contains(&x);
                if !interior {
                    vals[z * ny * nx + y * nx + x] = 1.0;
                }
            }
        }
    }
    assert_eq!(count_components_3d(&vals, nz, ny, nx), 1);
    assert_eq!(count_cavities_3d(&vals, nz, ny, nx), 1);
    let image = make_mask_3d(vals.clone(), [nz, ny, nx]);
    let skel = values_3d(&Skeletonization::new().apply(&image));
    assert!(
        skel.iter().filter(|&&v| v > 0.5).count() < vals.iter().filter(|&&v| v > 0.5).count(),
        "thinning must remove voxels"
    );
    assert_eq!(count_components_3d(&skel, nz, ny, nx), 1);
    assert_eq!(
        count_cavities_3d(&skel, nz, ny, nx),
        1,
        "topology-preserving thinning must keep the enclosed cavity"
    );
}

#[test]
fn test_bg_components_6_adjacent_counterexamples() {
    // All 26 neighbours foreground: T̄₆ = 0 (removal would create a cavity).
    let mut full = [true; 27];
    full[13] = false;
    assert_eq!(fg_components_26(&full), 1);
    assert_eq!(bg_components_6_adjacent(&full), 0);
    // One-voxel wall in the z = 1 plane: background on both sides, T̄₆ = 2.
    let mut wall = [false; 27];
    for y in 0..3 {
        for x in 0..3 {
            wall[9 + y * 3 + x] = true;
        }
    }
    wall[13] = false;
    assert_eq!(fg_components_26(&wall), 1);
    assert_eq!(bg_components_6_adjacent(&wall), 2);
    // A surface voxel of a solid block: background on one side only.
    let mut half = [false; 27];
    half[9..].fill(true);
    half[13] = false;
    assert_eq!(bg_components_6_adjacent(&half), 1);
}
