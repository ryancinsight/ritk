use super::{
    gabor_image_source, gaussian_image_source, grid_image_source, physical_point_image_source,
};

/// Peak at the mean voxel, value = scale; symmetric falloff matching
/// `exp(−½·((p−mean)/sigma)²)`. 1-D along x: size 9, sigma 6, mean 8, scale 100,
/// origin 2, spacing 1 → physical p = 2+x, peak at x=6 (p=8). Pinned by sitk.
#[test]
fn gaussian_source_matches_physical_formula() {
    let (buf, dims) = gaussian_image_source(
        [9, 1, 1],
        [6.0, 1.0, 1.0],
        [8.0, 0.0, 0.0],
        100.0,
        [2.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    );
    assert_eq!(dims, [1, 1, 9]);
    // Peak at x=6 (physical 8 == mean).
    assert_eq!(buf.iter().cloned().fold(f32::MIN, f32::max), buf[6]);
    assert!((buf[6] - 100.0).abs() < 1e-3, "peak {}", buf[6]);
    for (x, &got) in buf.iter().enumerate() {
        let p = 2.0 + x as f64;
        let exp = 100.0 * (-0.5 * ((p - 8.0) / 6.0_f64).powi(2)).exp();
        assert!((got as f64 - exp).abs() < 1e-3, "x={x}: {got} vs {exp}");
    }
}

/// 3-D separability: the value at the centre voxel equals the product of the
/// per-axis Gaussians (a constant 1 here since each axis peaks at its mean).
#[test]
fn gaussian_source_3d_peak_is_scale() {
    let (buf, dims) = gaussian_image_source(
        [5, 5, 5],
        [2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0], // mean at index 2 each axis (origin 0, spacing 1)
        50.0,
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    );
    assert_eq!(dims, [5, 5, 5]);
    let center = (2 * 5 + 2) * 5 + 2;
    assert!((buf[center] - 50.0).abs() < 1e-3, "center {}", buf[center]);
}

/// 1-D grid: dark on grid lines (x=0,4,8), bright between. Pinned by sitk:
/// `gridSpacing=4, sigma=0.5, scale=255` → x=0→0, x=1→220.49, x=2→254.83.
#[test]
fn grid_source_dark_lines_bright_between() {
    let (buf, dims) = grid_image_source(
        [12, 1, 1],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [4.0, 4.0, 4.0],
        [0.0, 0.0, 0.0],
        255.0,
        [true, false, false],
    );
    assert_eq!(dims, [1, 1, 12]);
    assert!(buf[0].abs() < 1e-2, "line x=0 should be ~0, got {}", buf[0]);
    assert!((buf[1] - 220.49).abs() < 0.1, "x=1: {}", buf[1]);
    assert!((buf[2] - 254.83).abs() < 0.1, "x=2: {}", buf[2]);
    assert!(buf[4].abs() < 1e-2, "line x=4 should be ~0, got {}", buf[4]);
}

/// Regression (#1250): ITK normalises each axis profile by its maximum over
/// the sampled pixels, so an off-pixel grid offset still reaches exactly 0
/// (unnormalised: min 0.39·scale).
#[test]
fn grid_source_off_pixel_offset_reaches_zero() {
    let (buf, _) = grid_image_source(
        [64, 1, 1],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [4.0, 4.0, 4.0],
        [0.5, 0.0, 0.0],
        1.0,
        [true, false, false],
    );
    let min = buf.iter().copied().fold(f32::INFINITY, f32::min);
    let max = buf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(min.abs() < 1e-6, "min {min}");
    assert!((max - 0.9817).abs() < 1e-3, "max {max}");
}

/// Regression (#1250): overlapping lines (σ ≈ grid spacing / 2) must stay in
/// `[0, scale]` in 1-D, 2-D and 3-D (unnormalised factors went negative).
#[test]
fn grid_source_wide_lines_stay_in_range() {
    for which in [
        [true, false, false],
        [true, true, false],
        [true, true, true],
    ] {
        let (buf, _) = grid_image_source(
            [16, 16, 16],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [4.0, 4.0, 4.0],
            [0.0, 0.0, 0.0],
            100.0,
            which,
        );
        assert!(
            buf.iter().all(|&v| (0.0..=100.0).contains(&v)),
            "{which:?}: values out of [0, scale]"
        );
        assert!(buf.iter().any(|&v| v == 0.0), "{which:?}: no dark line");
    }
}

/// ITK clamps `GridOffset ≤ GridSpacing`: offset 5 behaves as offset 4.
#[test]
fn grid_source_offset_clamped_to_spacing() {
    let run = |off: f64| {
        grid_image_source(
            [16, 1, 1],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [4.0, 4.0, 4.0],
            [off, 0.0, 0.0],
            1.0,
            [true, false, false],
        )
        .0
    };
    assert_eq!(run(5.0), run(4.0));
}

/// Physical-point source: component d holds `origin_d + index_d·spacing_d`.
/// size [3,2,1] (x,y,z), origin (2,3,4), spacing (10,20,30): voxel (z0,y1,x2)
/// → (2+2·10, 3+1·20, 4) = (22, 23, 4). Pinned by sitk.
#[test]
fn physical_point_source_holds_coordinate() {
    let ([cx, cy, cz], dims) =
        physical_point_image_source([3, 2, 1], [2.0, 3.0, 4.0], [10.0, 20.0, 30.0]);
    assert_eq!(dims, [1, 2, 3]);
    let (z, y, x) = (0usize, 1usize, 2usize);
    let i = (z * 2 + y) * 3 + x; // flat index into [1, 2, 3]
    assert_eq!((cx[i], cy[i], cz[i]), (22.0, 23.0, 4.0));
    // voxel (0,0,0) holds the origin.
    assert_eq!((cx[0], cy[0], cz[0]), (2.0, 3.0, 4.0));
}

/// Gabor real part: Gaussian envelope × cosine along x. 1-D size 11, sigma 2,
/// mean 5, freq 0.1 → peak 1 at x=5; x=4 → env·cos = e^-0.125·cos(0.2π) = 0.714.
/// Pinned by sitk.
#[test]
fn gabor_source_envelope_times_cosine() {
    let (buf, dims) = gabor_image_source(
        [11, 1, 1],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
        [5.0, 0.0, 0.0],
        0.1,
    );
    assert_eq!(dims, [1, 1, 11]);
    assert!((buf[5] - 1.0).abs() < 1e-4, "peak {}", buf[5]);
    assert!((buf[4] - 0.714).abs() < 1e-3, "x=4: {}", buf[4]);
    assert!((buf[0] - (-0.0439)).abs() < 1e-3, "x=0: {}", buf[0]);
}
