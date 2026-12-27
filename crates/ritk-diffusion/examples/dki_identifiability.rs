//! Review harness for independent synthetic DKI tensor fixtures.
//!
//! Usage: cargo run -p ritk-diffusion --example dki_identifiability --
//! bvals bvecs signals.csv output.csv [prepared|per-voxel]
//! CSV input has no header; each row is a voxel in acquisition order.

use ritk_diffusion::dki::{diagnose_dki_scheme, estimate_dki, KtiConfig, PreparedDki};
use ritk_diffusion_scheme::{read_fsl_scheme, FslAxes};
use std::{
    fs,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        (4..=5).contains(&args.len()),
        "expected bval bvec signals output [prepared|per-voxel]"
    );
    let scheme = read_fsl_scheme(
        &fs::read_to_string(&args[0])?,
        &fs::read_to_string(&args[1])?,
        FslAxes::Voxel,
    )?;
    let config = KtiConfig::default();
    let d = diagnose_dki_scheme(&scheme, config.b0_threshold())?;
    let mut stderr = std::io::stderr().lock();
    writeln!(stderr, "{d:?}")?;
    let t0 = Instant::now();
    let prepared = PreparedDki::new(&scheme, &config)?;
    let prepare_time = t0.elapsed();
    let all = fs::read_to_string(&args[2])?;
    let voxels = all
        .lines()
        .map(|line| {
            line.split(',')
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let direct = args.get(4).is_some_and(|mode| mode == "per-voxel");
    let start = Instant::now();
    let fits = voxels
        .iter()
        .map(|samples| {
            if direct {
                estimate_dki(&scheme, samples, &config)
            } else {
                prepared.fit(samples)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let elapsed = start.elapsed();
    let mut residuals = tyche_core::CheckedMoments::<f64>::new();
    for fit in &fits {
        residuals.update(fit.residual_norm())?;
    }
    writeln!(
        stderr,
        "residual_mean={:?} sample_variance={:?}",
        residuals.mean()?,
        residuals.variance::<tyche_core::SampleVariance>().ok()
    )?;
    let mut out = BufWriter::new(fs::File::create(&args[3])?);
    writeln!(out, "voxel,md,fa,mk,ak,rk,converged,residual_norm")?;
    for (i, fit) in fits.iter().enumerate() {
        writeln!(
            out,
            "{i},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{},{:.17e}",
            fit.md(),
            fit.fa(),
            fit.mk(),
            fit.ak(),
            fit.rk(),
            u8::from(fit.converged()),
            fit.residual_norm()
        )?;
    }
    out.flush()?;
    writeln!(
        stderr,
        "voxels={} setup={prepare_time:?} fit={elapsed:?} direct={direct}",
        fits.len()
    )?;
    Ok(())
}
