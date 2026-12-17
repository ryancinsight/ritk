//! Peak-extraction tests for [`FodField::find_peaks`]: one peak per fibre axis.
//!
//! The fODF holds only even degrees, so f(d) = f(−d) and `d`, `−d` are one
//! fibre (#1603). MRtrix `sh2peaks` and DIPY `peak_directions` report one
//! peak per axis; these tests pin the same contract.
use super::tests::{scheme, two_fibre_signal, weighting};
use super::*;

fn unit(v: [f64; 3]) -> [f64; 3] {
    let norm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
    v.map(|c| c / norm)
}

fn abs_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).abs()
}

/// No two reported peaks may be the same axis (antipodal or coincident).
fn assert_axially_distinct(peaks: &[FodPeak]) {
    for (i, a) in peaks.iter().enumerate() {
        for b in &peaks[i + 1..] {
            let dot = abs_dot(a.direction, b.direction);
            assert!(
                dot <= 0.996,
                "peaks {:?} and {:?} are one axis (|dot| = {dot})",
                a.direction,
                b.direction
            );
        }
    }
}

/// Assert the top two peaks are the two fibre axes, one each.
fn assert_top_two_match(peaks: &[FodPeak], axis_a: [f64; 3], axis_b: [f64; 3], min_dot: f64) {
    assert!(peaks.len() >= 2, "expected two peaks, got {}", peaks.len());
    let (p0, p1) = (peaks[0].direction, peaks[1].direction);
    let between = abs_dot(p0, p1);
    assert!(
        between < 0.5,
        "top two peaks are one fibre: |dot| = {between}"
    );
    let straight = abs_dot(p0, axis_a).min(abs_dot(p1, axis_b));
    let crossed = abs_dot(p0, axis_b).min(abs_dot(p1, axis_a));
    let matched = straight.max(crossed);
    assert!(
        matched > min_dot,
        "top two peaks {p0:?}, {p1:?} must match axes {axis_a:?}, {axis_b:?}; worst |dot| = {matched}"
    );
}

/// Truncated-delta fODF `f = Σ wᵢ δ_L(dᵢ)`: `c_j = Σ wᵢ Y_j(dᵢ)` on the even
/// degree-8 basis, the synthetic oracle of #1603. It isolates `find_peaks`
/// from the NNLS fit (#1220), which adds lobes of its own on oblique fibres.
fn truncated_delta(fibres: &[(f64, [f64; 3])]) -> Result<FodField, CsdError> {
    let basis = RealSphericalHarmonicBasis::new(8)?;
    let directions: Vec<[f64; 3]> = fibres.iter().map(|(_, d)| *d).collect();
    let design = basis.design_matrix(&directions)?;
    let coefficients: Box<[f64]> = (0..basis.num_coefficients())
        .map(|j| {
            fibres
                .iter()
                .enumerate()
                .map(|(i, (w, _))| w * design[[i, j]])
                .sum()
        })
        .collect();
    Ok(FodField::from_coefficients(
        coefficients,
        basis,
        1.0,
        0.0,
        0,
        true,
        GradientFrame::Lps,
    ))
}

#[test]
fn single_oblique_fibre_has_exactly_one_peak() -> Result<(), CsdError> {
    let axis = unit([0.3, 0.5, 0.81]);
    let fod = truncated_delta(&[(1.0, axis)])?;

    let peaks = fod.find_peaks(50, 100, 0.1)?;
    assert_eq!(peaks.len(), 1, "one fibre must give one peak: {peaks:?}");
    let dot = abs_dot(peaks[0].direction, axis);
    assert!(dot > 0.99, "peak must lie on the fibre axis: |dot| = {dot}");
    Ok(())
}

#[test]
fn two_oblique_fibres_give_two_distinct_axes() -> Result<(), CsdError> {
    // Unequal, non-equatorial fibres (the #1603 repro) so neither peak sits
    // on a grid symmetry plane.
    let axis_a = unit([0.5_f64.cos(), 0.5_f64.sin(), 0.3]);
    let axis_b = unit([2.1_f64.cos(), 2.1_f64.sin(), -0.2]);
    let fod = truncated_delta(&[(0.6, axis_a), (0.4, axis_b)])?;

    let peaks = fod.find_peaks(50, 100, 0.1)?;
    assert_axially_distinct(&peaks);
    assert_top_two_match(&peaks, axis_a, axis_b, 0.99);
    Ok(())
}

#[test]
fn two_fibre_fod_has_two_peaks() -> Result<(), CsdError> {
    let scheme = scheme(120);
    let response = ResponseFunction::from_tensor(3_000.0, 0.0017, 0.0003, 8)?;
    let config = CsdConfig::new(8, weighting(50.0), NnlsConfig::default())?;
    let axis_a = [1.0_f64, 0.0, 0.0];
    let axis_b = [0.0_f64, 1.0, 0.0];
    let signals = two_fibre_signal(&scheme, axis_a, axis_b, 0.5);
    let fod = estimate_fod(&scheme, &signals, &response, &config)?;

    let peaks = fod.find_peaks(50, 100, 0.1)?;
    assert_axially_distinct(&peaks);
    // The first two peaks must be the two fibre axes, one each.
    assert_top_two_match(&peaks, axis_a, axis_b, 0.85);
    Ok(())
}

#[test]
fn azimuth_wraps_on_the_grid_and_polar_rows_do_not_wrap() {
    for width in [1, 2, 7, 64, 99, 100] {
        let grid = SphericalFodGrid {
            shape: [3, width],
            values: vec![0.0; 3 * width].into_boxed_slice(),
        };
        for i in 0..3 * width {
            let mut actual: Vec<_> = grid.neighbours(i).collect();
            actual.sort_unstable();
            let expected: Vec<_> = (0..3 * width)
                .filter(|&j| {
                    let delta = (i % width).abs_diff(j % width);
                    i != j && (i / width).abs_diff(j / width) <= 1 && delta.min(width - delta) <= 1
                })
                .collect();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn regional_maxima_reject_flat_fields_and_shelves() {
    for (values, expected) in [
        ([2., 2., 2., 2., 2., 2.], vec![]),
        ([2., 2., 2., 3., 0., 0.], vec![3]),
        ([2., 2., 0., 1., 0., 2.], vec![0, 3]),
    ] {
        let grid = SphericalFodGrid {
            shape: [1, 6],
            values: Box::new(values),
        };
        let mut seen = [false; 6];
        let mut pending = Vec::new();
        let actual: Vec<_> = (0..6)
            .filter_map(|i| grid.peak_sample(i, &mut seen, &mut pending))
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn symmetric_crossing_and_polar_cap_survive_grid_ties() -> Result<(), CsdError> {
    let x = [1., 0., 0.];
    let y = [0., 1., 0.];
    let z = [0., 0., 1.];
    let crossing = truncated_delta(&[(0.5, x), (0.5, y)])?;
    let polar = truncated_delta(&[(1., z)])?;
    for (rows, cols) in [(25, 50), (24, 48), (50, 100), (51, 99)] {
        let peaks = crossing.find_peaks(rows, cols, 0.5)?;
        assert_eq!(peaks.len(), 2, "{rows} {cols} {peaks:?}");
        assert_top_two_match(&peaks, x, y, 0.997);
        let peaks = polar.find_peaks(rows, cols, 0.5)?;
        assert_eq!(peaks.len(), 1);
        assert!(abs_dot(peaks[0].direction, z) > 0.997);
    }
    Ok(())
}

#[test]
fn oblique_peak_tracks_rotations_across_the_seam() -> Result<(), CsdError> {
    use aequitas::systems::si::{
        quantities::Angle,
        units::{Degree, Radian},
    };
    let limit = Angle::from_unit::<Degree>(2.6);
    for degrees in [-3.0, -1.0, 0.0, 1.0, 3.0, 91.0, 179.0] {
        let phi = Angle::<f64>::from_unit::<Degree>(degrees).in_unit::<Radian>();
        let axis = unit([phi.cos(), phi.sin(), 0.37]);
        let peaks = truncated_delta(&[(1.0, axis)])?.find_peaks(50, 100, 0.5)?;
        assert_eq!(peaks.len(), 1);
        let error = Angle::from_unit::<Radian>(abs_dot(peaks[0].direction, axis).min(1.0).acos());
        assert!(
            error < limit,
            "azimuth {degrees}, error {} degrees",
            error.in_unit::<Degree>()
        );
    }
    Ok(())
}

#[test]
fn mirrored_peak_grid_matches_direct_harmonics() -> Result<(), CsdError> {
    let fod = truncated_delta(&[(0.6, unit([1., 2., 3.])), (0.4, unit([2., -1., 0.]))])?;
    for (rows, cols) in [(1, 2), (24, 48), (25, 50), (50, 100), (51, 99)] {
        let direct = fod.evaluate_on_grid(rows, cols)?;
        let search = fod.sample_grid(rows, cols, true)?;
        assert_eq!(direct.shape(), search.shape());
        assert_eq!(search.values().len(), rows * cols);
        for (&a, &b) in direct.values().iter().zip(search.values()) {
            assert!((a - b).abs() < 1e-12);
        }
        if cols % 2 == 1 {
            assert_eq!(direct, search);
        }
    }
    Ok(())
}
