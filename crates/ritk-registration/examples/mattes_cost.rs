//! Same source used on both revisions by the hosted Mattes comparison.

use std::hint::black_box;
use std::io::{self, Write};
use std::time::Instant;

use anyhow::{bail, ensure, Result};
use leto::Array3;
use ritk_registration::classical::engine::ClassicalConfig;
use ritk_registration::{
    AffineTransform, HistogramEstimator, ImageRegistration, IntensityRange,
    MutualInformationMetric, NmiNormalization,
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().expect("estimator");
    let driver = args.next().expect("motion");
    let side = args.next().expect("side").parse::<usize>()?;
    let image = |shift: f64| {
        let data = (0..side.pow(3))
            .map(|i| {
                let x = (i % side) as f64 - shift;
                let y = (i / side % side) as f64;
                let z = (i / side / side) as f64;
                (0.09 * x + 0.05 * z).sin() + (0.14 * y - 0.03 * x).cos()
            })
            .collect();
        Array3::from_vec([side; 3], data).expect("cube")
    };
    let fixed = image(0.0);
    let moving = image(1.25);
    let range = IntensityRange::try_new(-2.0, 2.0)?;
    let metric = match mode.as_str() {
        "default" => MutualInformationMetric::default(),
        "mattes" => MutualInformationMetric::with_ranges(
            32,
            range,
            range,
            NmiNormalization::MeanEntropy,
            HistogramEstimator::MattesCubicBSpline,
        )?,
        _ => bail!("unknown estimator"),
    };
    let engine = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations: 1,
            ..ClassicalConfig::default()
        },
        metric,
    );
    let mut pose = AffineTransform::IDENTITY;
    pose.0[3] = 0.125;
    let start = Instant::now();
    let result = match driver.as_str() {
        "translation" => engine.translation_registration_mutual_info(&moving, &fixed, &pose),
        "affine" => engine.affine_registration_mutual_info(&moving, &fixed, &pose),
        _ => bail!("unknown motion"),
    }?;
    let elapsed = start.elapsed().as_nanos();
    ensure!(black_box(result.quality.mutual_information).is_finite());
    writeln!(io::stdout().lock(), "{elapsed}")?;
    Ok(())
}
