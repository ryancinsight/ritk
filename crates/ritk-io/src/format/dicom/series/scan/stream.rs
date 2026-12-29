//! Publish exactly one complete membership group at each certified boundary.
use super::super::{members::stream_members, DicomDisplayEvent};
use super::{limits, parser, partition, DicomReadBudget, Member};
use crate::format::dicom::reader::dicomdir::{directory, Directory, Membership};
use anyhow::{ensure, Result};
use std::{collections::HashMap, path::Path};

pub(in crate::format::dicom::series) fn visit(
    path: &Path,
    budget: &DicomReadBudget,
    mut report: impl FnMut(DicomDisplayEvent<'_>) -> Result<()>,
) -> Result<()> {
    let mut index = Membership::new();
    let source = directory(path, budget, Some(&mut index))?;
    // Only the validated index permits early publication. Preflight the
    // entire file set before allowing the first complete group through.
    let indexed = if let Directory::Indexed(entries) = &source {
        limits::preflight(entries, budget)?;
        true
    } else {
        false
    };
    let mut declared = 0;
    // This iterator owns a bounded Vec. Its greatest ordinal fits usize.
    // Probe the next loose path only once the visitor accepts this image.
    let entries = source.candidates(true, None).enumerate().map(|(i, path)| {
        let path = path?;
        if !indexed {
            limits::check_count(i + 1, budget)?;
            limits::charge(&path, budget, &mut declared)?;
        }
        Ok(path)
    });
    let mut remaining = HashMap::new();
    for &uid in index.values() {
        *remaining.entry(uid).or_insert(0usize) += 1;
    }
    // DICOMDIR repeated references were deduplicated by path in both maps.
    // Every successful parse consumes one previously verified path. A
    // changed UID or a newly unclassified object invalidates that proof.
    let parse = parser(budget, true);
    let read = |path: &mut std::path::PathBuf, bytes| {
        let expected = index.get(path).copied();
        let member = parse(path, bytes)?;
        if indexed {
            ensure!(
                matches!(&member, Some(Member::Series(row,_)) if Some(row.uid)==expected),
                "DICOMDIR member changed series during discovery"
            );
        }
        Ok(member)
    };
    let mut groups = HashMap::<_, Vec<Member>>::new();
    let mut unindexed = Vec::new();
    stream_members(entries, budget, read, |member| {
        match &member {
            Member::Series(row, frames) => {
                let uid = row.uid;
                report(DicomDisplayEvent::Image {
                    patient: &row.patient_id,
                    uid: &uid,
                    frames: *frames,
                })?;
                if let Some(left) = remaining.get_mut(&uid) {
                    groups.entry(uid).or_default().push(member);
                    *left -= 1;
                    if *left == 0 {
                        let complete = groups.remove(&uid).expect("just admitted a member");
                        report(DicomDisplayEvent::Ready(partition(complete)))?;
                    }
                    return Ok(());
                }
            }
            Member::Standalone(row) => report(DicomDisplayEvent::Image {
                patient: &row.patient_id,
                uid: "",
                frames: Some(1),
            })?,
        }
        unindexed.push(member);
        Ok(())
    })?;
    ensure!(
        remaining.values().all(|&left| left == 0),
        "incomplete DICOMDIR membership"
    );
    if !unindexed.is_empty() {
        report(DicomDisplayEvent::Ready(partition(unindexed)))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
