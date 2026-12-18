//! Native release comparison of hard-information consumer entry points.
//! Inputs are integer categories spanning their exact range, so the legacy
//! and corrected binning contracts agree. Boundary changes are tested separately.

use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use ritk_statistics::{
    joint_entropy, marginal_entropy, mutual_information, normalized_mutual_information,
    symmetric_uncertainty,
};

fn entropy(counts: &[u32], total: u32) -> f64 {
    if counts.len() > 64 {
        let (left, right) = counts.split_at(counts.len() / 2);
        return entropy(left, total) + entropy(right, total);
    }
    counts
        .iter()
        .filter(|&&count| count != 0)
        .map(|&count| {
            let probability = f64::from(count) / f64::from(total);
            -probability * probability.ln()
        })
        .sum()
}

fn qualify_workload(bins: u16, workload: &str) -> anyhow::Result<()> {
    const SAMPLES: u32 = 1_048_576;
    let width = usize::from(bins);
    let mut first = Vec::new();
    let mut second = Vec::new();
    let mut first_counts = vec![0_u32; width];
    let mut second_counts = vec![0_u32; width];
    let mut joint_counts = vec![0_u32; width * width];
    for sample in 0..SAMPLES {
        let row = u16::try_from(sample % u32::from(bins))?;
        let col = u16::try_from((sample / u32::from(bins)) % u32::from(bins))?;
        let (left, right) = match workload {
            "independent" => (row, col),
            "correlated" => (row, row),
            "constant" => (0, 0),
            "skewed" => {
                if sample.is_multiple_of(8) || sample < u32::from(bins) {
                    (row, col)
                } else {
                    (0, 0)
                }
            }
            _ => anyhow::bail!("unknown workload"),
        };
        first.push(f32::from(left));
        second.push(f32::from(right));
        first_counts[usize::from(left)] += 1;
        second_counts[usize::from(right)] += 1;
        joint_counts[usize::from(left) * width + usize::from(right)] += 1;
    }
    let first_entropy = entropy(&first_counts, SAMPLES);
    let second_entropy = entropy(&second_counts, SAMPLES);
    let joint = entropy(&joint_counts, SAMPLES);
    let sum = first_entropy + second_entropy;
    let mi = (sum - joint).max(0.0);
    let nmi = if joint < f64::EPSILON {
        1.0
    } else {
        sum / joint
    };
    let uncertainty = if sum < 1e-15 { 0.0 } else { 2.0 * mi / sum };
    let run = |metric| match metric {
        "marginal" => marginal_entropy(black_box(&first), width),
        "joint" => joint_entropy(black_box(&first), black_box(&second), width),
        "mi" => mutual_information(black_box(&first), black_box(&second), width),
        "nmi" => normalized_mutual_information(black_box(&first), black_box(&second), width),
        "su" => symmetric_uncertainty(black_box(&first), black_box(&second), width),
        _ => unreachable!(),
    };
    for (metric, expected) in [
        ("marginal", first_entropy),
        ("joint", joint),
        ("mi", mi),
        ("nmi", nmi),
        ("su", uncertainty),
    ] {
        let value = run(metric)?;
        anyhow::ensure!(
            (value - expected).abs() <= 1e-9,
            "{workload}/{bins}/{metric}: {value} != {expected}"
        );
        for _ in 0..3 {
            black_box(run(metric)?);
        }
        let mut durations = [0_u128; 9];
        for duration in &mut durations {
            let start = Instant::now();
            black_box(run(metric)?);
            *duration = start.elapsed().as_nanos();
        }
        durations.sort_unstable();
        writeln!(
            std::io::stdout().lock(),
            "HARD_INFORMATION,{workload},{bins},{metric},{},{value:.17},{expected:.17}",
            durations[4]
        )?;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    for bins in [32, 256, 1024] {
        for workload in ["independent", "correlated", "constant", "skewed"] {
            qualify_workload(bins, workload)?;
        }
    }
    Ok(())
}
