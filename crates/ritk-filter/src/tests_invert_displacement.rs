use super::InvertDisplacementField;
use ritk_image::test_support as ts;
use ritk_image::Image;
use ritk_tensor_ops::extract_vec_infallible;

type B = coeus_core::SequentialBackend;

fn img(data: Vec<f32>, dims: [usize; 3]) -> Image<f32, B, 3> {
    ts::make_image::<f32, B, 3>(data, dims)
}

/// The inverse of the zero field is the zero field (exactly).
#[test]
fn invert_zero_field_is_zero() {
    let dims = [4, 5, 6];
    let n: usize = dims.iter().product();
    let z = || img(vec![0.0f32; n], dims);
    let (vx, vy, vz) = InvertDisplacementField::default()
        .apply(&z(), &z(), &z())
        .expect("Cartesian test grid");
    for c in [&vx, &vy, &vz] {
        let (v, _) = extract_vec_infallible(c);
        assert!(v.iter().all(|&x| x == 0.0), "zero field inverts to zero");
    }
}

/// For a spatially constant displacement `u = (a, 0, 0)`, the interior of the
/// inverse converges to `−a` (since `v + u(x+v) = v + a = 0`).
#[test]
fn invert_constant_field_interior_is_negated() {
    let dims = [7, 7, 7];
    let n: usize = dims.iter().product();
    let a = 0.5f32;
    let dx = img(vec![a; n], dims);
    let zero = img(vec![0.0f32; n], dims);
    let (vx, vy, vz) = InvertDisplacementField::default()
        .apply(&dx, &zero, &zero)
        .expect("Cartesian test grid");
    let (vxv, _) = extract_vec_infallible(&vx);
    let center = (3 * 7 + 3) * 7 + 3; // (z,y,x) = (3,3,3)
    assert!(
        (vxv[center] + a as f64 as f32).abs() < 0.2,
        "interior inverse x = {} should approach -{a}",
        vxv[center]
    );
    let (vyv, _) = extract_vec_infallible(&vy);
    let (vzv, _) = extract_vec_infallible(&vz);
    assert!(
        vyv[center].abs() < 1e-4 && vzv[center].abs() < 1e-4,
        "orthogonal components stay ~0"
    );
}

/// Output geometry matches the input field.
#[test]
fn invert_preserves_geometry() {
    let dims = [3, 4, 5];
    let n: usize = dims.iter().product();
    let z = || img(vec![0.0f32; n], dims);
    let (vx, _, _) = InvertDisplacementField::default()
        .apply(&z(), &z(), &z())
        .expect("Cartesian test grid");
    assert_eq!(vx.shape(), dims);
    assert_eq!(vx.spacing()[0], 1.0);
}

/// Build a `[z,y,x]` field image with an explicit direction.
fn img_dir(data: Vec<f32>, dims: [usize; 3], rows: [[f64; 3]; 3]) -> Image<f32, B, 3> {
    use ritk_spatial::{Direction, Point, Spacing};
    Image::from_flat_on(
        data,
        dims,
        Point::origin(),
        Spacing::new([1.0, 1.0, 1.0]),
        Direction::from_rows(rows),
        &B::default(),
    )
    .expect("valid test image")
}

/// Max/mean of the physical residual `‖v(x) + u(x + v(x))‖` on voxels at least
/// two from the border, sampling `u` at the physical point through the grid
/// geometry (ITK's interpolator semantics).
fn physical_residual(
    u: [&[f32]; 3],
    v: [&[f32]; 3],
    dims: [usize; 3],
    geom: &ritk_spatial::CartesianGridGeometry<3>,
) -> (f64, f64) {
    let [nz, ny, nx] = dims;
    let ud: Vec<Vec<f64>> = u
        .iter()
        .map(|c| c.iter().map(|&x| x as f64).collect())
        .collect();
    let (mut mx, mut sum, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for z in 2..nz - 2 {
        for y in 2..ny - 2 {
            for x in 2..nx - 2 {
                let i = (z * ny + y) * nx + x;
                let vv = [v[0][i] as f64, v[1][i] as f64, v[2][i] as f64];
                let p = geom.point(ritk_spatial::ContinuousIndex::new([
                    z as f64, y as f64, x as f64,
                ]));
                let c = geom.index(&ritk_spatial::Point::new([
                    p[0] + vv[0],
                    p[1] + vv[1],
                    p[2] + vv[2],
                ]));
                let r: f64 = (0..3)
                    .map(|d| {
                        let s = vv[d] + super::interp_component(&ud[d], dims, c[0], c[1], c[2]);
                        s * s
                    })
                    .sum::<f64>()
                    .sqrt();
                mx = mx.max(r);
                sum += r;
                cnt += 1;
            }
        }
    }
    (mx, sum / cnt as f64)
}

/// Regression (#1242): the inverse must converge for a flipped direction as
/// well as for the conventional axial one. `u` is sampled at the physical
/// point `p + v`; mapping `v` to an index as `v ⊘ spacing` (direction ignored)
/// left a ~1.4 mm residual on this 2 mm field with x and y flipped.
#[test]
fn invert_honours_direction_cosines() {
    let n = 14usize;
    let dims = [n, n, n];
    let c = (n as f64 - 1.0) / 2.0;
    let mut g = vec![0.0f32; n * n * n];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let r2 = (x as f64 - c).powi(2) + (y as f64 - c).powi(2) + (z as f64 - c).powi(2);
                g[(z * n + y) * n + x] = (-r2 / (2.0 * 9.0)).exp() as f32;
            }
        }
    }
    let scaled = |a: f32| g.iter().map(|&v| a * v).collect::<Vec<f32>>();
    // Axial permutation (tensor z,y,x → world z,y,x) and the same with world
    // x and y flipped (RAS-stored data read into LPS).
    let axial = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let flipped = [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]];
    for rows in [axial, flipped] {
        let (ux, uy, uz) = (scaled(2.0), scaled(1.0), scaled(0.5));
        let (fx, fy, fz) = (
            img_dir(ux.clone(), dims, rows),
            img_dir(uy.clone(), dims, rows),
            img_dir(uz.clone(), dims, rows),
        );
        let (vx, vy, vz) = InvertDisplacementField::default()
            .apply(&fx, &fy, &fz)
            .expect("Cartesian test grid");
        let (vxv, _) = extract_vec_infallible(&vx);
        let (vyv, _) = extract_vec_infallible(&vy);
        let (vzv, _) = extract_vec_infallible(&vz);
        let geom = fx.grid_geometry().expect("Cartesian");
        let (mx, mean) = physical_residual([&ux, &uy, &uz], [&vxv, &vyv, &vzv], dims, &geom);
        assert!(
            mx < 0.15 && mean < 0.01,
            "{rows:?}: residual max {mx}, mean {mean}"
        );
    }
}
