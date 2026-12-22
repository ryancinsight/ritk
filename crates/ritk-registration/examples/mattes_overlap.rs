//! Drive the production metric and optimizers from scripts/validate_mattes_overlap.py.

use std::io::{self, Read, Write};

use anyhow::{bail, ensure, Result};
use leto::Array3;
use ritk_registration::classical::engine::ClassicalConfig;
use ritk_registration::{AffineTransform, ImageRegistration, MutualInformationMetric};

fn main() -> Result<()> {
    let (shape, step_multiplier, affine) = match std::env::args().nth(1).as_deref() {
        Some("translation") => ([13, 17, 23], 1.0, false),
        Some("shear") => ([12; 3], 5.0, true),
        _ => bail!("expected translation or shear"),
    };

    // Two z-major volumes followed by row-major fixed-to-moving 3x4 probes.
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let values = input
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    let n = shape.iter().product::<usize>();
    ensure!(values.len() >= 2 * n, "missing volume samples");
    let fixed = Array3::from_vec(shape, values[..n].to_vec()).expect("fixed shape");
    let moving = Array3::from_vec(shape, values[n..2 * n].to_vec()).expect("moving shape");
    let metric = MutualInformationMetric::default();
    let mut output = io::stdout().lock();
    let (probes, tail) = values[2 * n..].as_chunks::<12>();
    ensure!(tail.is_empty(), "incomplete transform");
    for probe in probes {
        let mut transform = AffineTransform::IDENTITY;
        transform.0[..12].copy_from_slice(probe);
        let (score, gradient) =
            metric.value_and_transform_derivative(&fixed, &moving, &transform)?;
        let count = score.valid_samples;
        let mi = score.mutual_information;
        ensure!((score.value - mi).abs() < 1e-12);
        write!(output, "{count} {mi}")?;
        for entry in gradient {
            write!(output, " {entry}")?;
        }
        writeln!(output)?;
    }

    let registration = ImageRegistration::with_config(
        ClassicalConfig {
            step_multiplier,
            max_iterations: 20,
            ..ClassicalConfig::default()
        },
        metric.clone(),
    );
    let identity = AffineTransform::IDENTITY;
    let result = if affine {
        registration.affine_registration_mutual_info(&moving, &fixed, &identity)?
    } else {
        registration.translation_registration_mutual_info(&moving, &fixed, &identity)?
    };
    let final_score = metric.evaluate_transform(&fixed, &moving, &result.transform)?;
    ensure!((final_score.value - result.quality.mutual_information).abs() < 1e-12);
    for entry in &result.transform.0[..12] {
        write!(output, "{entry} ")?;
    }
    writeln!(output)?;
    Ok(())
}
