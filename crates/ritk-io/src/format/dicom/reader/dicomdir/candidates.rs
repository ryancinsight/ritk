//! Bounded directory snapshot with deferred content probes.
use super::super::detection::{dicom_name, probe};
use super::{is_dicomdir, read_dicomdir, DicomReadBudget, Membership};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// Enumerate names before probing content. A single authoritative index
/// replaces the full directory even when that index lists no images.
pub(in crate::format::dicom) enum Directory {
    Indexed(Vec<PathBuf>),
    Loose(Vec<PathBuf>),
}

#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
mod ordered;

/// The handle, if present, is just a prefix hint. The budgeted reader
/// separately opens and validates every admitted path before parsing it.
struct Candidate {
    path: PathBuf,
    handle: Option<std::fs::File>,
}

fn named_candidate(path: &Path, include_acr: bool) -> bool {
    dicom_name(path)
        || (include_acr
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("acr")))
}

fn open_candidate(path: PathBuf, include_acr: bool, selected: Option<&Path>) -> Result<Candidate> {
    let named = selected == Some(path.as_path()) || named_candidate(&path, include_acr);
    let handle = if named {
        None
    } else {
        Some(std::fs::File::open(&path).context("failed to open a DICOM directory entry")?)
    };
    Ok(Candidate { path, handle })
}

impl Candidate {
    fn probe(self) -> Result<Option<PathBuf>> {
        if let Some(file) = self.handle {
            if !probe(file).context("failed to probe a DICOM directory entry")? {
                return Ok(None);
            }
        }
        Ok(Some(self.path))
    }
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
            if indexed {
                return Some(Ok(entry));
            }
            open_candidate(entry, include_acr, selected)
                .and_then(Candidate::probe)
                .transpose()
        })
    }

    pub(in crate::format::dicom) fn stream(
        self,
        mut accept: impl FnMut(PathBuf) -> Result<()>,
    ) -> Result<()> {
        #[cfg(not(windows))]
        let source = self;
        #[cfg(windows)]
        let source = match self {
            Self::Loose(paths)
                if paths.len() > 1 && paths.iter().any(|p| !named_candidate(p, true)) =>
            {
                let width = std::thread::available_parallelism()
                    .context("failed to determine DICOM file opener count")?;
                return ordered::visit(paths, width, accept);
            }
            other => other,
        };
        source
            .candidates(true, None)
            .try_for_each(|item| accept(item?))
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
