use super::super::basis::{evaluate_bspline_displacement, init_control_grid};
use super::super::pyramid::refine_control_grid;
use super::super::volume_dims::VolumeDims;

#[test]
fn refine_doubles_grid_points() {
    let ctrl_dims = [5, 6, 7];
    let ctrl_spacing = [8.0, 8.0, 8.0];
    let cn = ctrl_dims[0] * ctrl_dims[1] * ctrl_dims[2];

    let cp_z = vec![0.0_f32; cn];
    let cp_y = vec![0.0_f32; cn];
    let cp_x = vec![0.0_f32; cn];

    let (_, _, _, new_dims, new_spacing) =
        refine_control_grid(&cp_z, &cp_y, &cp_x, &ctrl_dims, &ctrl_spacing);

    // new_dims = 2 * old - 2: fine node j sits at voxel (j − 1)·h/2 (#1187).
    assert_eq!(new_dims[0], 2 * ctrl_dims[0] - 2);
    assert_eq!(new_dims[1], 2 * ctrl_dims[1] - 2);
    assert_eq!(new_dims[2], 2 * ctrl_dims[2] - 2);

    // Spacing halved.
    for d in 0..3 {
        assert!(
            (new_spacing[d] - ctrl_spacing[d] / 2.0).abs() < 1e-12,
            "spacing mismatch at dim {}: {} vs {}",
            d,
            new_spacing[d],
            ctrl_spacing[d] / 2.0
        );
    }
}

/// Regression for #1187: refinement must preserve the represented field
/// exactly, `f_refined(x) == f_coarse(x)` at every voxel. Indexing the dyadic
/// subdivision from `Q[0]` instead of `Q[1]` translated the field by `+h/2`
/// voxels per level (a single bump peak moved from voxel 32 to 36).
#[test]
fn refine_preserves_displacement_field_at_every_voxel() {
    let dims = [20usize, 24, 28];
    let ctrl_spacing = [8.0, 4.0, 8.0];
    let ctrl_dims = init_control_grid(VolumeDims(dims), &ctrl_spacing);
    let cn = ctrl_dims[0] * ctrl_dims[1] * ctrl_dims[2];
    // Deterministic pseudo-random interior control points.
    let value = |i: usize, salt: usize| {
        let h = (i * 2_654_435_761 + salt * 40_503) % 1000;
        (h as f32 / 500.0) - 1.0
    };
    let cp_z: Vec<f32> = (0..cn).map(|i| value(i, 1)).collect();
    let cp_y: Vec<f32> = (0..cn).map(|i| value(i, 2)).collect();
    let cp_x: Vec<f32> = (0..cn).map(|i| value(i, 3)).collect();

    let coarse = evaluate_bspline_displacement(
        &cp_z,
        &cp_y,
        &cp_x,
        &ctrl_dims,
        &ctrl_spacing,
        VolumeDims(dims),
    );
    let (fz, fy, fx, fine_dims, fine_spacing) =
        refine_control_grid(&cp_z, &cp_y, &cp_x, &ctrl_dims, &ctrl_spacing);
    let fine =
        evaluate_bspline_displacement(&fz, &fy, &fx, &fine_dims, &fine_spacing, VolumeDims(dims));
    for (name, a, b) in [
        ("z", &coarse.z, &fine.z),
        ("y", &coarse.y, &fine.y),
        ("x", &coarse.x, &fine.x),
    ] {
        let max_err = a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "{name}: refined field differs by {max_err}");
    }
}
