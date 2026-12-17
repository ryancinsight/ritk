//! Run as a temporary example with the pre-change CSD module beside it.
#[path = "baseline/csd.rs"]
pub mod baseline;

use apollo_sht::RealSphericalHarmonicBasis;
use ritk_diffusion::csd::FodField;
use ritk_diffusion_scheme::GradientFrame;
use std::hint::black_box;
use std::io::{self, Write};
use std::time::Instant;

fn elapsed(mut search: impl FnMut()) -> u128 {
    let start = Instant::now();
    for _ in 0..3 {
        search();
    }
    start.elapsed().as_nanos() / 3
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let basis = RealSphericalHarmonicBasis::new(8)?;
    let axes = [[0.8, 0.0, 0.6], [0.0, 1.0, 0.0]];
    let design = basis.design_matrix(&axes)?;
    let coefficients: Box<[f64]> = (0..basis.num_coefficients())
        .map(|j| 0.6 * design[[0, j]] + 0.4 * design[[1, j]])
        .collect();
    let old = baseline::FodField::from_coefficients(
        coefficients.clone(),
        basis.clone(),
        1.,
        0.,
        0,
        true,
        GradientFrame::Lps,
    );
    let new = FodField::from_coefficients(coefficients, basis, 1., 0., 0, true, GradientFrame::Lps);
    let peaks = new.find_peaks(50, 100, 0.1)?;
    assert!(peaks.len() >= 2);
    for (peak, axis) in peaks.iter().zip(axes) {
        let dot = peak
            .direction
            .iter()
            .zip(axis)
            .map(|(x, y)| x * y)
            .sum::<f64>();
        assert!(dot.abs() > 2.6_f64.to_radians().cos());
    }
    let previous = || {
        black_box(
            black_box(&old)
                .find_peaks(50, 100, 0.1)
                .expect("valid baseline grid"),
        );
    };
    let candidate = || {
        black_box(
            black_box(&new)
                .find_peaks(50, 100, 0.1)
                .expect("valid candidate grid"),
        );
    };
    previous();
    candidate();
    let mut output = io::stdout().lock();
    let mut ratios = Vec::new();
    for i in 0..12 {
        let (a, b) = if i % 2 == 0 {
            (elapsed(previous), elapsed(candidate))
        } else {
            let b = elapsed(candidate);
            (elapsed(previous), b)
        };
        assert!(a > 0 && b > 0);
        writeln!(output, "CSD_PAIR baseline_ns={a} candidate_ns={b}")?;
        ratios.push(b as f64 / a as f64);
    }
    ratios.sort_by(f64::total_cmp);
    let ratio = f64::midpoint(ratios[5], ratios[6]);
    writeln!(output, "CSD_RESULT median_candidate_over_baseline={ratio:.5}")?;
    assert!(ratio < 1.0, "CSD peak search lost the expected speedup");
    Ok(())
}
