//! Independent perspective depth clipping coverage in a known camera frame.

use super::*;
use gaia::domain::topology::PackedRows;

#[test]
fn mesh_depth_clip_matches_analytic_ray_depth() {
    let camera = MeshCamera {
        eye: [0.0; 3],
        target: [0.0, 0.0, -1.0],
        fov_y: PI / 2.0,
        near: 1.0,
        far: 4.0,
        ..Default::default()
    };
    let renderer = MeshRenderer::new(64, 64);
    // The projected triangle has these fixed NDC vertices at any positive
    // camera depth (the focal scale is one). Only its depth varies.
    let xy = [[-0.75, -0.75], [0.75, -0.75], [0.0, 0.75]];
    for depths in [
        [0.5_f32; 3],
        [2.0; 3],
        [8.0; 3],
        [0.5, 2.0, 2.0],
        [8.0, 2.0, 2.0],
    ] {
        let mesh = VtkPolyData {
            points: xy
                .into_iter()
                .zip(depths)
                .map(|([x, y], d)| [x * d, y * d, -d])
                .collect(),
            polygons: PackedRows::from_rows(vec![[0, 1, 2]]),
            ..Default::default()
        };
        let image = renderer.render(&mesh, &camera, &PhongMaterial::default(), &[]);
        let mut visible = 0;
        let mut clipped = 0;
        for row in 0_u16..64 {
            for col in 0_u16..64 {
                let x = (f64::from(col) + 0.5) / 32.0 - 1.0;
                let y = 1.0 - (f64::from(row) + 0.5) / 32.0;
                let b2 = (y + 0.75) / 1.5;
                let b1 = (x + 0.75 * (1.0 - b2)) / 1.5;
                let b0 = 1.0 - b1 - b2;
                // Keep the oracle away from triangle/clip boundaries where
                // independently evaluated float rounding may differ.
                let weights = [b0, b1, b2];
                if weights.iter().any(|w| w.abs() < 1e-6) {
                    continue;
                }
                let alpha = image[(usize::from(row) * 64 + usize::from(col)) * 4 + 3];
                if weights.iter().any(|&w| w < 0.0) {
                    assert_eq!(alpha, 0);
                    continue;
                }
                // Perspective-correct camera depth is the reciprocal of the
                // interpolated reciprocal depths, not a linear world Z.
                let depth = weights
                    .into_iter()
                    .zip(depths)
                    .map(|(w, d)| w / f64::from(d))
                    .sum::<f64>()
                    .recip();
                if (depth - 1.0).abs() < 1e-5 || (depth - 4.0).abs() < 1e-5 {
                    continue;
                }
                if (1.0..=4.0).contains(&depth) {
                    assert_eq!(alpha, 255, "depths={depths:?}, pixel={row},{col}");
                    visible += 1;
                } else {
                    assert_eq!(alpha, 0, "depths={depths:?}, pixel={row},{col}");
                    clipped += 1;
                }
            }
        }
        if depths[0] != depths[1] {
            assert!(visible > 0 && clipped > 0);
        } else if depths[0] == 2.0 {
            assert!(visible > 0 && clipped == 0);
        } else {
            assert!(visible == 0 && clipped > 0);
        }
    }
}

#[test]
fn mesh_eye_plane_clip_matches_analytic_ray_intersection() {
    let camera = MeshCamera {
        eye: [0.0; 3],
        target: [0.0, 0.0, -1.0],
        fov_y: PI / 2.0,
        near: 1.0,
        far: 4.0,
        ..Default::default()
    };
    let renderer = MeshRenderer::new(64, 64);
    // The triangle lies on z = 1.75*y - 1.25. Its upper vertex
    // is behind the eye, but the lower part intersects the visible frustum.
    let mesh = VtkPolyData {
        points: vec![
            [-2.0, -1.0, -3.0],
            [2.0, -1.0, -3.0],
            [0.0, 1.0, 0.5],
        ],
        polygons: PackedRows::from_rows(vec![[0, 1, 2]]),
        ..Default::default()
    };
    let image = renderer.render(&mesh, &camera, &PhongMaterial::default(), &[]);
    let mut visible = 0;
    let mut clipped = 0;
    for row in 0_u16..64 {
        for col in 0_u16..64 {
            let x = (f64::from(col) + 0.5) / 32.0 - 1.0;
            let y = 1.0 - (f64::from(row) + 0.5) / 32.0;
            // Ray (x*d, y*d, -d) intersects the analytic plane.
            let depth = 1.25 / (1.0 + 1.75 * y);
            let world_y = y * depth;
            let world_x = x * depth;
            let edge = 1.0 - world_y - world_x.abs();
            if (depth - 1.0).abs() < 1e-5
                || (depth - 4.0).abs() < 1e-5
                || (world_y + 1.0).abs() < 1e-5
                || edge.abs() < 1e-5
            {
                continue;
            }
            let expected = (1.0..=4.0).contains(&depth) && world_y >= -1.0 && edge >= 0.0;
            let alpha = image[(usize::from(row) * 64 + usize::from(col)) * 4 + 3];
            assert_eq!(alpha, if expected { 255 } else { 0 }, "pixel={row},{col}");
            if expected {
                visible += 1;
            } else {
                clipped += 1;
            }
        }
    }
    assert!(visible > 0 && clipped > 0);
}
