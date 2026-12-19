//! Repeated in-memory public image reads. Timings exclude setup and file I/O.
use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_nifti::read_nifti_from_bytes;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "run with a shared fixture on the benchmark runner"]
fn measure_decode() -> Result<()> {
    let input = fs::read(std::env::var("NIFTI_INPUT")?)?;
    let decode = || read_nifti_from_bytes(black_box(&input), &SequentialBackend);
    for _ in 0..4 {
        black_box(decode()?);
    }
    let start = Instant::now();
    for _ in 0..32 {
        black_box(decode()?);
    }
    fs::write(
        std::env::var("NIFTI_TIME")?,
        start.elapsed().as_nanos().to_string(),
    )?;
    Ok(())
}
