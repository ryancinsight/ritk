//! Bounded directory snapshot with deferred content probes.
use super::super::detection::probe_file;
use super::{is_dicomdir, read_dicomdir, DicomReadBudget, Membership};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// Enumerate names before probing content. A single authoritative index
/// replaces the full directory even when that index lists no images.
pub(in crate::format::dicom) enum Directory {
    Indexed(Vec<PathBuf>),
    Loose(Vec<PathBuf>),
}

impl Directory {
    pub(in crate::format::dicom) fn candidates(
        self,
        include_acr: bool,
        selected: Option<&Path>,
    ) -> impl Iterator<Item = Result<PathBuf>> {
        let (entries, indexed) = match self {
            Self::Indexed(paths) => (paths, true),
            Self::Loose(paths) => (paths, false),
        };
        entries.into_iter().filter_map(move |entry| {
            if indexed
                || selected == Some(entry.as_path())
                || (include_acr
                    && entry
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("acr")))
            {
                return Some(Ok(entry));
            }
            match probe_file(&entry).context("failed to probe a DICOM directory entry") {
                Ok(true) => Some(Ok(entry)),
                Ok(false) => None,
                Err(error) => Some(Err(error)),
            }
        })
    }
}

pub(in crate::format::dicom) fn directory(
    path: &Path,
    budget: &DicomReadBudget,
    membership: Option<&mut Membership>,
) -> Result<Directory> {
    if is_dicomdir(path) && !path.is_dir() {
        return read_dicomdir(path, budget, membership).map(Directory::Indexed);
    }
    let mut entries = Vec::new();
    for (ordinal, entry) in std::fs::read_dir(path)
        .context("failed to read DICOM directory")?
        .enumerate()
    {
        let next_count = ordinal
            .checked_add(1)
            .context("DICOM directory entry count overflow")?;
        let budget_count = u64::try_from(next_count)
            .context("DICOM directory entry count does not fit the parser budget")?;
        budget
            .parser()
            .checked_elements(
                budget_count,
                std::mem::size_of::<PathBuf>(),
                "DICOM directory entries",
            )
            .context("DICOM directory entry count exceeds parse budget")?;
        // Snapshot file kinds during name enumeration. A later disappearance
        // must surface as an I/O error, never as an omitted image. Include all
        // directory entries in the structural limit, even skipped subfolders.
        let entry = entry.context("failed to inspect DICOM directory entry")?;
        let kind = entry
            .file_type()
            .context("failed to inspect DICOM entry type")?;
        let name = entry.path();
        if is_dicomdir(&name) || kind.is_file() || (kind.is_symlink() && name.is_file()) {
            entries
                .try_reserve(1)
                .context("failed to reserve DICOM directory entry storage")?;
            entries.push(name);
        }
    }
    let indexes: Vec<_> = entries.iter().filter(|entry| is_dicomdir(entry)).collect();
    match indexes.as_slice() {
        [] => {
            entries.sort();
            Ok(Directory::Loose(entries))
        }
        [index] => read_dicomdir(index, budget, membership).map(Directory::Indexed),
        _ => bail!("multiple DICOMDIR indexes in one directory"),
    }
}
