//! Metadata preflight for strict reads and the interactive catalog.
use super::DicomReadBudget;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub(super) fn preflight(entries: &[PathBuf], budget: &DicomReadBudget) -> Result<()> {
    check_count(entries.len(), budget)?;
    let mut declared = 0;
    for entry in entries {
        charge(entry, budget, &mut declared)?;
    }
    Ok(())
}

pub(super) fn check_count(count: usize, budget: &DicomReadBudget) -> Result<()> {
    budget
        .checked_instances(count)
        .context("DICOM catalog candidate count exceeds budget")?;
    Ok(())
}

/// All lengths are nonnegative. Bounding each partial sum is equivalent
/// to bounding the final sum and rejects the first excess before its read.
/// The reader independently accounts for actual bytes in case files grow.
pub(super) fn charge(entry: &Path, budget: &DicomReadBudget, total: &mut usize) -> Result<()> {
    let declared = std::fs::metadata(entry)
        .context("failed to inspect discovered DICOM member")?
        .len();
    let member_bytes = budget
        .parser()
        .checked_bytes(declared, "DICOM catalog member")
        .context("discovered DICOM member exceeds parse budget")?;
    *total = total
        .checked_add(member_bytes)
        .context("DICOM catalog encoded byte total overflow")?;
    budget
        .checked_retained_bytes(*total)
        .context("DICOM catalog encoded bytes exceed budget")?;
    Ok(())
}
