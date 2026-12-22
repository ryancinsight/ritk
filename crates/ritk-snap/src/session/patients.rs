//! Local append-only index of registered session files for native clients.
//! Use a private application directory. Paths and source metadata are sensitive.

use super::workspace::{open_registered_workspace, OpenedWorkspace};
use super::{read_snapshot, save_to_file, StudySource};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Each revision is a complete viewer snapshot referencing immutable asset revisions.
pub struct PatientDatabase {
    root: PathBuf,
}

fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

impl PatientDatabase {
    /// Create or reconnect to an application-owned directory.
    pub fn open(root: &Path) -> Result<Self> {
        ensure!(!root.as_os_str().is_empty(), "empty database path");
        fs::create_dir_all(root)?;
        Ok(Self {
            root: root.canonicalize()?,
        })
    }

    /// List opaque IDs and latest revisions without opening any acquisitions.
    /// Always verify the selected revision via restore before displaying it.
    pub fn list(&self) -> Result<BTreeMap<String, u64>> {
        let mut latest = BTreeMap::new();
        self.visit_records(|id, version| {
            let current = latest.entry(id.to_owned()).or_insert(0);
            *current = version.max(*current);
        })?;
        Ok(latest)
    }

    /// Index saved revisions newest first, without opening any manifests or assets.
    pub fn history(&self) -> Result<BTreeMap<String, Vec<u64>>> {
        let mut records = BTreeMap::<String, Vec<u64>>::new();
        self.visit_records(|id, version| {
            records.entry(id.to_owned()).or_default().push(version);
        })?;
        for versions in records.values_mut() {
            versions.sort_unstable_by(|a, b| b.cmp(a));
        }
        Ok(records)
    }

    fn visit_records(&self, mut visit: impl FnMut(&str, u64)) -> Result<()> {
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some((id, number)) = name
                .to_str()
                .and_then(|s| s.strip_prefix("patient-"))
                .and_then(|s| s.strip_suffix(".json"))
                .and_then(|s| s.rsplit_once('-'))
            else {
                continue;
            };
            let Ok(version) = number.parse::<u64>() else {
                continue;
            };
            if valid_id(id) && version > 0 && version.to_string() == number {
                ensure!(entry.file_type()?.is_file(), "invalid patient record");
                visit(id, version);
            }
        }
        Ok(())
    }

    fn path(&self, id: &str, version: u64) -> Result<PathBuf> {
        ensure!(valid_id(id) && version > 0, "invalid patient key");
        Ok(self.root.join(format!("patient-{id}-{version}.json")))
    }

    /// Resolve a selected revision for the native registered workspace chooser.
    pub fn manifest(&self, id: &str, version: u64) -> Result<PathBuf> {
        let path = self.path(id, version)?;
        ensure!(
            fs::symlink_metadata(&path)?.is_file(),
            "expected a regular patient record"
        );
        Ok(path)
    }

    /// Recheck all source revisions and decode the complete registered workspace.
    pub fn restore(&self, id: &str, version: u64) -> Result<OpenedWorkspace> {
        open_registered_workspace(&self.manifest(id, version)?)
    }

    /// Import a registered manifest. Pass zero for a new patient, otherwise
    /// the selected latest version. Concurrent writers cannot replace a record.
    pub fn append(&self, id: &str, expected: u64, source: &Path) -> Result<u64> {
        let version = expected.checked_add(1).context("revision overflow")?;
        let destination = self.path(id, version)?;
        ensure!(
            self.list()?.get(id).copied().unwrap_or(0) == expected,
            "patient revision conflict"
        );
        let source = std::path::absolute(source)?;
        let mut snapshot = read_snapshot(&source)?;
        let graph = snapshot
            .registered_workspace
            .as_mut()
            .context("patient import requires a registered workspace")?;
        // Preserve the original manifest's relative-path base, including the
        // exact ordered DICOM membership. Never recapture a changed digest.
        for volume in std::iter::once(&mut graph.primary).chain(&mut graph.secondary) {
            for file in &mut volume.revisions {
                file.path = file.resolved_path(&source);
            }
            match &mut volume.source {
                StudySource::Path(path) => path.clone_from(&volume.revisions[0].path),
                StudySource::Dicom { files, .. } => {
                    for (path, revision) in files.iter_mut().zip(&volume.revisions) {
                        path.clone_from(&revision.path);
                    }
                }
            }
        }
        snapshot.source = Some(graph.primary.source.clone());
        graph.labels.file.path = graph.labels.file.resolved_path(&source);
        for mesh in &mut graph.meshes {
            mesh.file.path = mesh.file.resolved_path(&source);
        }
        let staged = tempfile::NamedTempFile::new_in(&self.root)?.into_temp_path();
        save_to_file(&snapshot, staged.as_ref())?;
        open_registered_workspace(staged.as_ref())?;
        staged.persist_noclobber(destination)?;
        Ok(version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::workspace::tests::fixture;
    use ritk_annotation::LabelId;

    #[test]
    fn registered_patient_history_orders_sparse_revisions_numerically() -> Result<()> {
        let root = tempfile::tempdir()?;
        let db = PatientDatabase::open(root.path())?;
        for suffix in ["2", "10", "0", "01", "+3", "bad", "18446744073709551615"] {
            fs::write(
                root.path().join(format!("patient-case-a-{suffix}.json")),
                [],
            )?;
        }
        let history = db.history()?;
        assert_eq!(history.len(), 1);
        assert_eq!(history["case-a"], [u64::MAX, 10, 2]);
        assert_eq!(db.list()?["case-a"], u64::MAX);
        Ok(())
    }

    #[test]
    fn registered_patient_database_restart_and_revision_conflicts() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("workspace.json");
        let catalog = root.path().join("patients");
        let mut snapshot = fixture(&source)?;
        snapshot.coronal_slice = 1;
        save_to_file(&snapshot, &source)?;
        let db = PatientDatabase::open(&catalog)?;
        for key in ["", "../escape", "A", "a/b", "x:y"] {
            assert!(db.append(key, 0, &source).is_err());
        }
        assert_eq!(db.append("case-1", 0, &source)?, 1);
        assert!(db.append("case-1", 0, &source).is_err());
        snapshot.coronal_slice = 2;
        save_to_file(&snapshot, &source)?;
        std::thread::scope(|scope| {
            let first = scope.spawn(|| db.append("case-1", 1, &source));
            let other = db.append("case-1", 1, &source);
            let result = first.join().expect("writer thread");
            assert_ne!(result.is_ok(), other.is_ok());
            assert_eq!(result.or(other).expect("winning writer"), 2);
        });
        assert!(db.append("case-1", 1, &source).is_err());
        fs::remove_file(&source)?;
        let reopened = PatientDatabase::open(&catalog)?;
        assert_eq!(reopened.list()?, BTreeMap::from([("case-1".into(), 2)]));
        assert_eq!(reopened.restore("case-1", 1)?.snapshot().coronal_slice, 1);
        let subject = reopened.restore("case-1", 2)?;
        assert_eq!(subject.snapshot().coronal_slice, 2);
        assert_eq!(subject.meshes().len(), 1);
        assert_eq!(subject.labels().as_slice()[4], 12);
        assert_eq!(
            subject.label_at_secondary_voxel(0, [2, 1, 1])?,
            Some(LabelId(16_777_217))
        );
        fs::write(root.path().join("mr.nii.gz"), b"stale")?;
        let record = reopened.manifest("case-1", 2)?;
        assert!(reopened.append("case-2", 0, &record).is_err());
        assert!(reopened.restore("case-1", 2).is_err());
        assert_eq!(reopened.list()?.len(), 1);
        Ok(())
    }
}
