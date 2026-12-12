//! Headless repaired-copy export using the same provider as AsterSlice.
//!
//! Usage: cargo run -p ritk-io --example repair_dicom_study -- INPUT OUTPUT
//!        [--locations] [--recover-native]
//! Native recovery is opt-in and does not guess missing SOP identities or codecs.
//! Source files are never overwritten. Counts are not a complete IOD audit.
//! Opt-in locations contain relative filenames, which may identify patients.
//! The default report emits aggregate counts only.
#![expect(clippy::print_stdout, reason = "report is the example's output")]

use anyhow::{ensure, Context, Result};
use ritk_io::format::dicom::repair::{repair_dicom_study_with_input, StudyRepairInput};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().context("missing input study")?;
    let output = args.next().context("missing output folder")?;
    let mut show_locations = false;
    let mut policy = StudyRepairInput::Part10Only;
    for flag in args {
        if flag == "--locations" {
            ensure!(!show_locations, "duplicate --locations");
            show_locations = true;
        } else if flag == "--recover-native" {
            ensure!(
                policy == StudyRepairInput::Part10Only,
                "duplicate --recover-native"
            );
            policy = StudyRepairInput::RecoverNative;
        } else {
            anyhow::bail!("expected optional --locations or --recover-native");
        }
    }
    let report = repair_dicom_study_with_input(input, output, policy, |relative, location| {
        if show_locations {
            println!("provisional_unresolved_file={relative:?} location={location}");
        }
    })
    .map_err(|error| anyhow::Error::msg(error.diagnostic()))?;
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
    println!(
        "native_headers_recovered={} non_dicom_skipped={}",
        report.native_headers_recovered, report.non_dicom_skipped
    );
    println!(
        "preambles_restored={} retired_group_lengths_removed={}",
        report.preambles_restored, report.retired_group_lengths_removed
    );
    println!(
        "signed_instances_preserved={} signed_native_instances_preserved={}",
        report.signed_instances_preserved, report.signed_native_instances_preserved
    );
    Ok(())
}
