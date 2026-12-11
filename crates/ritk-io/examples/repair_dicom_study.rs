//! Headless repaired-copy export using the same provider as AsterSlice.
//!
//! Usage: cargo run -p ritk-io --example repair_dicom_study -- INPUT OUTPUT
//! Source files are never overwritten. Counts are not a complete IOD audit.
#![expect(clippy::print_stdout, reason = "report is the example's output")]

use anyhow::{ensure, Context, Result};
use ritk_io::format::dicom::repair::repair_dicom_study;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().context("missing input study")?;
    let output = args.next().context("missing output folder")?;
    ensure!(args.next().is_none(), "expected exactly two paths");
    let report = repair_dicom_study(input, output)?;
    println!(
        "instances={} repaired={} rewritten_times={} unresolved_times={}",
        report.instances_written,
        report.instances_repaired,
        report.values.times,
        report.unresolved.times
    );
    println!(
        "unresolved_dates={} unresolved_uids={} unresolved_nontext={}",
        report.unresolved.dates, report.unresolved.uids, report.unresolved.nontext_elements
    );
    Ok(())
}
