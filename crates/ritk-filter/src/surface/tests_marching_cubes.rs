//! Tests for marching_cubes
//! Extracted to keep the 500-line structural limit.
use super::*;
use gaia::domain::core::index::VertexId;

/// Collect all vertex positions as `Vec<[f64;3]>` via sequential VertexId.
fn collect_vertices(mesh: &crate::surface::Mesh) -> Vec<[f64; 3]> {
    (0..mesh.vertex_count())
        .map(|i| {
            let p = mesh.vertices.position(VertexId::new(i as u32));
            [p.x, p.y, p.z]
        })
        .collect()
}

fn mc_default() -> MarchingCubesFilter {
    MarchingCubesFilter::new()
}

// ─── Empty volume → no geometry ──────────────────────────────────────────

#[test]
fn all_zero_volume_produces_empty_mesh() {
    let data = vec![0.0f32; 3 * 3 * 3];
    let mesh = mc_default()
        .extract(&data, [3, 3, 3])
        .expect("valid volume");
    assert_eq!(mesh.face_count(), 0);
    assert_eq!(mesh.vertex_count(), 0);
}

#[test]
fn all_one_volume_produces_empty_mesh() {
    let data = vec![1.0f32; 3 * 3 * 3];
    let mesh = mc_default()
        .extract(&data, [3, 3, 3])
        .expect("valid volume");
    assert_eq!(mesh.face_count(), 0);
}

#[test]
fn volume_smaller_than_two_voxels_produces_empty_mesh() {
    let data = vec![1.0f32; 1 * 3 * 3];
    let mesh = mc_default()
        .extract(&data, [1, 3, 3])
        .expect("valid volume");
    assert_eq!(mesh.face_count(), 0);
}

// ─── Single-corner case: exactly one triangle ─────────────────────────────

#[test]
fn single_corner_active_produces_one_triangle() {
    // 2×2×2 volume: only voxel (0,0,0) = 1.0, rest = 0.0.
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0; // index 0 = iz=0, iy=0, ix=0
    let mesh = mc_default()
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    assert_eq!(
        mesh.face_count(),
        1,
        "expected exactly 1 triangle for single active corner"
    );
    assert_eq!(mesh.vertex_count(), 3);
    // gaia::IndexedMesh structural guarantees replace the old validate() check.
}

// ─── Analytical vertex positions ─────────────────────────────────────────

#[test]
fn single_corner_analytical_vertex_positions() {
    // 2×2×2, unit spacing, zero origin.
    // Corner 0 = 1.0, all others = 0.0.
    // Cube index = 1 → edges 0, 3, 8 cut.
    // Edge 0 (corners 0-1, vals 1.0-0.0): t=0.5 → physical [0.0, 0.0, 0.5]
    // Edge 3 (corners 3-0, vals 0.0-1.0): t=0.5 → physical [0.0, 0.5, 0.0]
    // Edge 8 (corners 0-4, vals 1.0-0.0): t=0.5 → physical [0.5, 0.0, 0.0]
    //   (z-component is the spacing[2]=1.0 direction for edge 8 (iz varies))
    // Physical [x,y,z]: x=ix*sx, y=iy*sy, z=iz*sz with sx=sy=sz=1.0.
    // Edge 0: ix goes from 0→1, iy=0, iz=0  → [0.0+0.5*1.0, 0.0, 0.0] = [0.5, 0.0, 0.0]
    // Edge 3: corner 3=(iz=0,iy=1,ix=0) → corner 0=(iz=0,iy=0,ix=0)
    //   iy goes from 1→0 → t=0.5 → [0.0, 0.5, 0.0]
    // Edge 8: corner 0=(0,0,0) → corner 4=(1,0,0)
    //   iz goes from 0→1 → t=0.5 → [0.0, 0.0, 0.5]
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0;
    let mesh = mc_default()
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    assert_eq!(mesh.face_count(), 1);
    // Collect all vertex positions via gaia VertexId.
    let verts = collect_vertices(&mesh);
    let mut xs: Vec<f64> = verts.iter().map(|v| v[0]).collect();
    let mut ys: Vec<f64> = verts.iter().map(|v| v[1]).collect();
    let mut zs: Vec<f64> = verts.iter().map(|v| v[2]).collect();
    xs.sort_by(|a, b| {
        a.partial_cmp(b)
            .expect("infallible: validated precondition")
    });
    ys.sort_by(|a, b| {
        a.partial_cmp(b)
            .expect("infallible: validated precondition")
    });
    zs.sort_by(|a, b| {
        a.partial_cmp(b)
            .expect("infallible: validated precondition")
    });
    // The 3 vertices are permutations of the 3 midpoints:
    // one vertex at x=0.5 (edge 0), one at y=0.5 (edge 3), one at z=0.5 (edge 8).
    let unique_nonzero_x = xs.iter().filter(|&&v| v > 0.01).count();
    let unique_nonzero_y = ys.iter().filter(|&&v| v > 0.01).count();
    let unique_nonzero_z = zs.iter().filter(|&&v| v > 0.01).count();
    assert_eq!(unique_nonzero_x, 1, "exactly one vertex has non-zero x");
    assert_eq!(unique_nonzero_y, 1, "exactly one vertex has non-zero y");
    assert_eq!(unique_nonzero_z, 1, "exactly one vertex has non-zero z");
    // All non-zero components are 0.5 (midpoint interpolation).
    for v in &verts {
        for &comp in v {
            assert!(
                comp == 0.0 || (comp - 0.5).abs() < 1e-5,
                "each component is either 0.0 or 0.5, got {comp}"
            );
        }
    }
}

// ─── Spacing and origin affect vertex positions ───────────────────────────

#[test]
fn spacing_scales_vertex_positions() {
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0;
    let mesh_unit = MarchingCubesFilter::new()
        .with_spacing([1.0, 1.0, 1.0])
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    let mesh_double = MarchingCubesFilter::new()
        .with_spacing([2.0, 2.0, 2.0])
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    assert_eq!(mesh_unit.face_count(), 1);
    assert_eq!(mesh_double.face_count(), 1);
    let verts_unit = collect_vertices(&mesh_unit);
    let verts_double = collect_vertices(&mesh_double);
    // All vertex positions should be exactly doubled.
    for (u, d) in verts_unit.iter().zip(verts_double.iter()) {
        for k in 0..3 {
            assert!(
                (d[k] - 2.0 * u[k]).abs() < 1e-5,
                "doubled spacing → doubled position: unit={} double={}",
                u[k],
                d[k]
            );
        }
    }
}

#[test]
fn origin_shifts_vertex_positions() {
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0;
    let origin = [10.0, 20.0, 30.0];
    let mesh_orig = MarchingCubesFilter::new()
        .with_origin([0.0; 3])
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    let mesh_shift = MarchingCubesFilter::new()
        .with_origin(origin)
        .extract(&data, [2, 2, 2])
        .expect("valid volume");
    let verts_orig = collect_vertices(&mesh_orig);
    let verts_shift = collect_vertices(&mesh_shift);
    for (u, s) in verts_orig.iter().zip(verts_shift.iter()) {
        assert!((s[0] - u[0] - origin[0]).abs() < 1e-4);
        assert!((s[1] - u[1] - origin[1]).abs() < 1e-4);
        assert!((s[2] - u[2] - origin[2]).abs() < 1e-4);
    }
}

// ─── Planar interface produces non-zero geometry ──────────────────────────

#[test]
fn planar_interface_produces_triangles() {
    // 3×4×4 volume: iz=0 all 1.0, iz=1,2 all 0.0.
    // Cubes at the iz=0/iz=1 boundary (cube z-index 0) will fire.
    let nz = 3usize;
    let ny = 4usize;
    let nx = 4usize;
    let mut data = vec![0.0f32; nz * ny * nx];
    for iy in 0..ny {
        for ix in 0..nx {
            data[iy * nx + ix] = 1.0;
        }
    }
    let mesh = mc_default()
        .extract(&data, [nz, ny, nx])
        .expect("valid volume");
    // The (ny-1)*(nx-1) = 9 cubes at z-level 0 each intersect the surface.
    // Each such cube has configuration 0b00001111 = 15 → 2 triangles → 9*2=18 triangles.
    // face_count() is invariant under vertex welding.
    assert_eq!(
        mesh.face_count(),
        18,
        "3×3 grid of cubes at z=0/1 interface should yield 18 triangles"
    );
    // gaia::IndexedMesh structural guarantees replace the old validate() check.
}

// ─── All vertex z-coordinates on planar interface ────────────────────────

#[test]
fn planar_interface_vertices_at_half_z() {
    // Same setup: iz=0 = 1.0, rest = 0.0.
    // All surface vertices must be at z = 0.5 (midpoint between iz=0 and iz=1).
    let nz = 3usize;
    let ny = 3usize;
    let nx = 3usize;
    let mut data = vec![0.0f32; nz * ny * nx];
    for iy in 0..ny {
        for ix in 0..nx {
            data[iy * nx + ix] = 1.0;
        }
    }
    let mesh = mc_default()
        .extract(&data, [nz, ny, nx])
        .expect("valid volume");
    assert!(mesh.face_count() > 0);
    for v in collect_vertices(&mesh) {
        assert!(
            (v[2] - 0.5).abs() < 1e-5,
            "z-coordinate of surface vertex must be 0.5 (midpoint), got {}",
            v[2]
        );
    }
}

// ─── Direction cosines rotate vertex positions ────────────────────────────

#[test]
fn oblique_direction_rotates_vertex_positions() {
    // Regression for ATLAS-RITK-TRANSFORM-DIRECTION-081: `extract` composed
    // origin and spacing but dropped the direction matrix, so an obliquely
    // acquired volume produced a plausible but displaced surface.
    //
    // Geometry: origin (10, 20, 30) mm, anisotropic spacing (2, 3, 4) mm in
    // (ix, iy, iz) order, and a proper rotation of the (x, y) plane by the
    // exact 3-4-5 angle (cos = 0.6, sin = 0.8):
    //
    //     D = [ 0.6  -0.8   0 ]     column 0 = physical direction of ix
    //         [ 0.8   0.6   0 ]     column 1 = physical direction of iy
    //         [ 0     0     1 ]     column 2 = physical direction of iz
    //
    // D is orthonormal with det = 0.36 + 0.64 = 1, so the mapping is a rigid
    // rotation and the expected coordinates below are exact rationals.
    //
    // The 2x2x2 single-active-corner fixture cuts edges 0, 3 and 8, whose
    // index-space midpoints are (ix, iy, iz) = (0.5, 0, 0), (0, 0.5, 0) and
    // (0, 0, 0.5). Hand-computing vertex = origin + D * (spacing (.) index):
    //
    //   edge 0: scaled = (1.0, 0, 0) -> D*scaled = ( 0.6, 0.8, 0) -> (10.6, 20.8, 30.0)
    //   edge 3: scaled = (0, 1.5, 0) -> D*scaled = (-1.2, 0.9, 0) -> ( 8.8, 20.9, 30.0)
    //   edge 8: scaled = (0, 0, 2.0) -> D*scaled = ( 0,   0,   2) -> (10.0, 20.0, 32.0)
    //
    // Dropping D instead yields (11.0, 20.0, 30.0) and (10.0, 21.5, 30.0) for
    // edges 0 and 3 — displaced by 0.89 mm and 2.28 mm respectively. Edge 8 is
    // unchanged because column 2 is already the identity, which is exactly why
    // an axis-aligned fixture cannot detect the defect.
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0;

    let direction = Direction::from_rows([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]]);
    assert!(
        direction.is_orthogonal(),
        "fixture direction must be orthonormal"
    );

    let mesh = MarchingCubesFilter::new()
        .with_origin([10.0, 20.0, 30.0])
        .with_spacing([2.0, 3.0, 4.0])
        .with_direction(direction)
        .extract(&data, [2, 2, 2])
        .expect("valid volume");

    assert_eq!(mesh.face_count(), 1);
    let verts = collect_vertices(&mesh);
    assert_eq!(verts.len(), 3);

    let expected = [[10.6, 20.8, 30.0], [8.8, 20.9, 30.0], [10.0, 20.0, 32.0]];
    for want in expected {
        let found = verts
            .iter()
            .any(|got| (0..3).all(|k| (got[k] - want[k]).abs() < 1e-9));
        assert!(
            found,
            "expected an oblique vertex at {want:?}, got {verts:?}"
        );
    }
}

#[test]
fn identity_direction_matches_the_direction_free_form() {
    // The axis-aligned bit-identity guard: with the identity direction the
    // emitted coordinates must be *exactly* the direction-free composition
    // `origin + spacing (.) index`, bit for bit, not merely within a tolerance.
    let mut data = vec![0.0f32; 8];
    data[0] = 1.0;

    let mesh = MarchingCubesFilter::new()
        .with_origin([10.0, 20.0, 30.0])
        .with_spacing([2.0, 3.0, 4.0])
        .with_direction(Direction::identity())
        .extract(&data, [2, 2, 2])
        .expect("valid volume");

    let mut got = collect_vertices(&mesh);
    let mut want = vec![
        [10.0 + 0.5 * 2.0, 20.0, 30.0],
        [10.0, 20.0 + 0.5 * 3.0, 30.0],
        [10.0, 20.0, 30.0 + 0.5 * 4.0],
    ];
    let order = |a: &[f64; 3], b: &[f64; 3]| {
        a.partial_cmp(b)
            .expect("invariant: fixture coordinates are finite")
    };
    got.sort_by(order);
    want.sort_by(order);
    assert_eq!(got, want, "identity direction must be bit-identical");
}

// ─── Winding: outward normals (#1228) ────────────────────────────────────

/// Signed volume `Σ a·(b×c)/6` of the mesh about `centre`: positive for
/// outward-wound closed surfaces.
fn signed_volume(mesh: &crate::surface::Mesh, centre: [f64; 3]) -> f64 {
    let p = |v: VertexId| {
        let q = mesh.vertices.position(v);
        [q.x - centre[0], q.y - centre[1], q.z - centre[2]]
    };
    mesh.faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.vertices.map(p);
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
        })
        .sum()
}

/// A bright ball (above iso inside) must give positive signed volume close
/// to 4/3·π·R³, for the identity direction and for a mirrored direction
/// (det = −1), which reverses the handedness of the index → physical map.
#[test]
fn ball_surface_is_outward_wound() {
    let n = 24usize;
    let c = (n - 1) as f64 / 2.0;
    let radius = 8.0;
    let mut data = Vec::with_capacity(n * n * n);
    for iz in 0..n {
        for iy in 0..n {
            for ix in 0..n {
                let r2 =
                    (ix as f64 - c).powi(2) + (iy as f64 - c).powi(2) + (iz as f64 - c).powi(2);
                data.push((radius - r2.sqrt()) as f32);
            }
        }
    }
    let ball = 4.0 / 3.0 * std::f64::consts::PI * radius * radius * radius;
    let directions = [
        Direction::identity(),
        // Tensor-to-(ix, iy, iz) column reversal, as `ritk-snap` passes it.
        Direction::from_rows([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        Direction::from_rows([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ];
    for direction in directions {
        let mesh = MarchingCubesFilter::new()
            .with_isovalue(0.0)
            .with_direction(direction)
            .extract(&data, [n, n, n])
            .expect("valid volume");
        assert!(mesh.face_count() > 1000);
        let centre = {
            let d =
                |r: usize| direction[(r, 0)] * c + direction[(r, 1)] * c + direction[(r, 2)] * c;
            [d(0), d(1), d(2)]
        };
        let volume = signed_volume(&mesh, centre);
        assert!(
            volume > 0.0 && (volume - ball).abs() < 0.03 * ball,
            "det {}: signed volume {volume}, ball {ball}",
            direction.determinant()
        );
    }
}

// ─── Small voxels and refused volumes ────────────────────────────────────

/// Vertices are shared by grid edge. Merging those closer than 1e-4 mm left 304 of
/// the 672 vertices of this ball.
#[test]
fn vertices_do_not_merge_in_a_volume_of_small_voxels() {
    let n = 20usize;
    let mut data = Vec::with_capacity(n * n * n);
    for index in 0..n * n * n {
        let node = [index % n, index / n % n, index / (n * n)];
        let r2: f64 = node.iter().map(|&i| (i as f64 - 9.5).powi(2)).sum();
        data.push((6.0 - r2.sqrt()) as f32);
    }
    for voxel in [1.0, 1e-4] {
        let mesh = MarchingCubesFilter::new()
            .with_isovalue(0.0)
            .with_spacing([voxel; 3])
            .extract(&data, [n; 3])
            .expect("valid volume");
        // Euler's formula for a closed surface without handles: V = F/2 + 2.
        assert_eq!((mesh.face_count(), mesh.vertex_count()), (1340, 672));
    }
}

#[test]
fn a_volume_that_is_not_a_grid_is_refused() {
    let data = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let filter = MarchingCubesFilter::new;
    let singular = Direction::from_rows([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    for refused in [
        filter().with_spacing([1.0, 0.0, 1.0]),
        filter().with_spacing([1.0, f64::NAN, 1.0]),
        filter().with_direction(singular),
    ] {
        let result = refused.extract(&data, [2; 3]);
        assert!(matches!(result, Err(SurfaceExtractionError::Geometry(_))));
    }
    for result in [
        filter().with_isovalue(f32::NAN).extract(&data, [2; 3]),
        filter().extract(&data, [2, 2, 3]),
    ] {
        assert!(matches!(result, Err(SurfaceExtractionError::Field(_))));
    }
}
